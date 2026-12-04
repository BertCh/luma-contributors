// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getGPURasterOrthorectificationParameterValues,
  GPURasterOrthorectification,
  GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH,
  type GPURasterOrthorectificationGeoid,
  type GPURasterOrthorectificationProps
} from '../../../src/raster-analysis/orthorectification/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CAMERA,
  computeFixtureReference,
  constantCamera,
  DEGREE,
  DESTINATION_GRID,
  ELEVATION,
  ELEVATION_GRID,
  GDAL_WARP,
  GEOID_GRID,
  GEOID_UNDULATION,
  IMAGE,
  IMAGE_HEIGHT,
  IMAGE_ORIGIN,
  IMAGE_WIDTH,
  METHODS,
  sampleCameraReference,
  sampleRasterReference,
  sharesGDALStencil
} from './orthorectification-oracle';

const PREFIX_WORDS = 5;
const SENTINEL = 123456;
const CELL_COUNT = 24;
const VALUE_TOLERANCE = 6e-4;

type Frame = {
  elevation?: Float32Array;
  elevationValidity?: Uint32Array;
  image?: Float32Array;
  imageValidity?: Uint32Array;
  geoidValidity?: Uint32Array;
  undulations?: readonly number[];
  parameters?: Float32Array;
};

type Run = (frame?: Frame) => Promise<{values: number[]; validity: number[]}>;

type Setup = {
  elevationGrid?: GPURasterMetadata;
  destinationGrid?: GPURasterMetadata;
  inputKind?: 'uint32' | 'texture';
};

async function withOrthorectification(
  method: NonNullable<GPURasterOrthorectificationProps['method']>,
  geoidGrid: GPURasterOrthorectificationGeoid['grid'] | undefined,
  check: (run: Run) => Promise<void>,
  setup: Setup = {}
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const {elevationGrid = ELEVATION_GRID, destinationGrid = DESTINATION_GRID, inputKind} = setup;
  const elevationCount = elevationGrid.width * elevationGrid.height;
  const cellCount = destinationGrid.width * destinationGrid.height;
  const buffers: Buffer[] = [];
  let texture: Texture | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  function port<Format extends 'float32' | 'float32x3' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const wordCount = PREFIX_WORDS + length * (format === 'float32x3' ? 3 : 1) + 1;
    const buffer = createOutputBuffer(graph.device, wordCount);
    buffers.push(buffer);
    buffer.write(
      format === 'uint32'
        ? new Uint32Array(wordCount).fill(SENTINEL)
        : new Float32Array(wordCount).fill(SENTINEL)
    );
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format, length, byteOffset: PREFIX_WORDS * 4}),
      write(data: Float32Array | Uint32Array) {
        buffer.write(data, PREFIX_WORDS * 4);
      }
    };
  }
  try {
    const image = inputKind === undefined ? port('image', 'float32', 72) : undefined;
    const integerImage = inputKind === 'uint32' ? port('image-integer', 'uint32', 72) : undefined;
    const imageValidity = port('image-validity', 'uint32', 72);
    let input: GPURasterBand;
    const imageMetadata = {id: 'image', validity: imageValidity.view};
    if (image) {
      input = {...imageMetadata, format: 'float32', storage: {kind: 'buffer', values: image.view}};
    } else if (integerImage) {
      input = {
        ...imageMetadata,
        format: 'uint32',
        storage: {kind: 'buffer', values: integerImage.view},
        scale: 2,
        offset: 5,
        noDataValue: 999
      };
    } else {
      const descriptor = {
        id: 'image-texture',
        format: 'rgba32float',
        width: IMAGE_WIDTH,
        height: IMAGE_HEIGHT,
        usage: Texture.SAMPLE | Texture.COPY_DST
      } as const;
      texture = device.createTexture(descriptor);
      const view = graph.createTextureView(graph.importTexture(descriptor, texture));
      input = {
        ...imageMetadata,
        format: 'float32',
        storage: {kind: 'texture', view, channel: 1},
        scale: 2,
        offset: 5,
        noDataValue: 999
      };
    }
    const elevation = port('dem', 'float32', elevationCount);
    const elevationValidity = port('dem-validity', 'uint32', elevationCount);
    const parameters = port(
      'parameters',
      'float32',
      GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH
    );
    const values = port('values', 'float32', cellCount);
    const validity = port('validity', 'uint32', cellCount);
    const geoidCount = geoidGrid ? geoidGrid.width * geoidGrid.height : 0;
    const geoidSamples = geoidGrid ? port('geoid-samples', 'float32x3', geoidCount) : undefined;
    const geoidValidity = geoidGrid ? port('geoid-validity', 'uint32', geoidCount) : undefined;
    graph.add(
      new GPURasterOrthorectification({
        input,
        imageWidth: IMAGE_WIDTH,
        imageHeight: IMAGE_HEIGHT,
        elevation: {
          id: 'dem',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view},
          validity: elevationValidity.view
        },
        elevationGrid,
        elevationVerticalDatum: geoidGrid ? 'EPSG:5773' : 'ellipsoidal',
        geoid:
          geoidGrid && geoidSamples && geoidValidity
            ? {
                grid: geoidGrid,
                sourceVerticalDatum: 'EPSG:5773',
                samples: geoidSamples.view,
                validity: geoidValidity.view
              }
            : undefined,
        destinationGrid,
        method,
        parameters: parameters.view,
        output: {values: values.view, validity: validity.view}
      })
    );
    const executable = graph.compile();
    compiled = executable;
    const packed = getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid,
      destinationGrid,
      imageOrigin: IMAGE_ORIGIN
    });
    await check(async (frame = {}) => {
      const pixels = frame.image ?? IMAGE;
      image?.write(pixels);
      integerImage?.write(Uint32Array.from(pixels));
      texture?.writeData(
        Float32Array.from({length: 4 * pixels.length}, (_, index) =>
          index % 4 === 1 ? pixels[Math.floor(index / 4)] : 1024
        )
      );
      imageValidity.write(frame.imageValidity ?? new Uint32Array(72).fill(1));
      elevation.write(
        frame.elevation ??
          (setup.elevationGrid ? new Float32Array(elevationCount).fill(100) : ELEVATION)
      );
      elevationValidity.write(frame.elevationValidity ?? new Uint32Array(elevationCount).fill(1));
      parameters.write(frame.parameters ?? packed);
      geoidSamples?.write(
        Float32Array.from({length: 3 * geoidCount}, (_, word) =>
          word % 3 === 2 ? (frame.undulations?.[Math.floor(word / 3)] ?? GEOID_UNDULATION) : 0
        )
      );
      geoidValidity?.write(frame.geoidValidity ?? new Uint32Array(geoidCount).fill(1));
      submitGraph(device, executable);
      const [allValues, allValidity] = await Promise.all([
        readFloat32(values.buffer),
        readUint32(validity.buffer)
      ]);
      for (const words of [allValues, allValidity]) {
        expect(words.slice(0, PREFIX_WORDS)).toEqual(Array(PREFIX_WORDS).fill(SENTINEL));
        expect(words.at(-1)).toBe(SENTINEL);
      }
      return {
        values: allValues.slice(PREFIX_WORDS, -1),
        validity: allValidity.slice(PREFIX_WORDS, -1)
      };
    });
  } finally {
    compiled?.destroy();
    texture?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function compare(actual: Awaited<ReturnType<Run>>, expected: readonly number[]) {
  expect(actual.validity).toEqual(expected.map(value => Number(Number.isFinite(value))));
  expected.forEach((value, cell) => {
    if (Number.isNaN(value)) expect(actual.values[cell], `cell ${cell}`).toBeNaN();
    else
      expect(Math.abs(actual.values[cell] - value), `cell ${cell}`).toBeLessThan(VALUE_TOLERANCE);
  });
}

it.each(
  METHODS
)('compares %s with a binary64 reference and GDAL RPC_DEM, and rewrites nodata on replay', async method => {
  await withOrthorectification(method, undefined, async run => {
    const ordinary = await run();
    compare(ordinary, computeFixtureReference(method));
    GDAL_WARP[0][method].forEach((value, cell) => {
      if (!sharesGDALStencil(method, cell, value)) return;
      if (value === -9999) expect(ordinary.values[cell]).toBeNaN();
      else expect(Math.abs(ordinary.values[cell] - value)).toBeLessThan(VALUE_TOLERANCE);
    });
    expect(ordinary.validity[11]).toBe(1);
    expect(ordinary.validity[0]).toBe(0); // DEM covered, image outside.

    const elevationValidity = new Uint32Array(32).fill(1);
    elevationValidity[11] = 0; // A nonzero DEM tap for cell 11.
    const maskedDEM = await run({elevationValidity});
    compare(maskedDEM, computeFixtureReference(method, {elevationValidity}));
    expect(maskedDEM.validity[11]).toBe(0);

    const imageValidity = new Uint32Array(72).fill(1);
    imageValidity[40] = 0; // Nearest selects this image pixel; bilinear and cubic also use it.
    const maskedImage = await run({imageValidity});
    compare(maskedImage, computeFixtureReference(method, {imageValidity}));
    expect(maskedImage.validity[11]).toBe(0);
    imageValidity.fill(1);
    imageValidity[22] = 0; // Row 2 is a negative-weight cubic tap at line 3.5.
    const maskedCubicHalo = await run({imageValidity});
    compare(maskedCubicHalo, computeFixtureReference(method, {imageValidity}));
    expect(maskedCubicHalo.validity[11]).toBe(Number(method !== 'cubic'));
    const image = new Float32Array(IMAGE);
    image[40] = NaN; // A valid mask word does not make a non-finite sample usable.
    compare(await run({image}), computeFixtureReference(method, {image}));
    compare(await run(), computeFixtureReference(method));
    const parameters = getGPURasterOrthorectificationParameterValues({
      model: constantCamera(4, 3.5),
      elevationGrid: ELEVATION_GRID,
      destinationGrid: DESTINATION_GRID,
      imageOrigin: IMAGE_ORIGIN
    });
    const fixedImagePoint = await run({parameters});
    const centerValue = sampleRasterReference(
      IMAGE,
      undefined,
      IMAGE_WIDTH,
      IMAGE_HEIGHT,
      4,
      3.5,
      method
    );
    // The camera always sees the image center. Only the DEM excludes the eastmost column.
    compare(
      fixedImagePoint,
      Array.from({length: CELL_COUNT}, (_, cell) => (cell % 8 === 7 ? NaN : centerValue))
    );
  });
});

it.each(
  METHODS
)('applies the positive geoid correction before RPC %s and propagates a geoid hole', async method => {
  await withOrthorectification(method, GEOID_GRID, async run => {
    const actual = await run();
    compare(actual, computeFixtureReference(method, {undulation: () => 12}));
    GDAL_WARP[1][method].forEach((value, cell) => {
      if (!sharesGDALStencil(method, cell, value)) return;
      if (value === -9999) expect(actual.values[cell]).toBeNaN();
      else expect(Math.abs(actual.values[cell] - value)).toBeLessThan(VALUE_TOLERANCE);
    });
    const geoidValidity = new Uint32Array([0, 1, 1, 1, 1, 1]);
    const masked = await run({geoidValidity});
    compare(
      masked,
      computeFixtureReference(method, {undulation: longitude => (longitude < 0 ? NaN : 12)})
    );
    expect(masked.validity[10]).toBe(0);
    expect(masked.validity[11]).toBe(1);
    const varied = await run({undulations: [0, 6, 12, 16, 22, 28]});
    compare(
      varied,
      computeFixtureReference(method, {
        undulation: (longitude, latitude) => 14 + 2 * longitude + 4 * latitude
      })
    );
    // At (0, 1), three quarters of the correction comes from the north row, giving
    // N = (6 + 3 * 22) / 4 = 18 and h = 104 + 18 = 122.
    expect(Math.abs(varied.values[3] - sampleCameraReference(0, 1, 122, method))).toBeLessThan(
      VALUE_TOLERANCE
    );
  });
});

it('samples coincident sheared area-grid centers without touching a masked neighbor', async () => {
  const grid = {
    width: 2,
    height: 2,
    pixelInterpretation: 'area',
    affine: [0.2, 0.5, 0, 0, 1, 0]
  } as const;
  const parameters = getGPURasterOrthorectificationParameterValues({
    model: constantCamera(4, 4),
    elevationGrid: grid,
    destinationGrid: grid,
    imageOrigin: IMAGE_ORIGIN
  });
  await withOrthorectification(
    'nearest',
    undefined,
    async run => {
      compare(await run({parameters, elevationValidity: Uint32Array.of(1, 0, 1, 1)}), [
        232,
        NaN,
        232,
        232
      ]);
    },
    {elevationGrid: grid, destinationGrid: grid}
  );
});

it('covers the exact decimal geoid endpoint and rejects a ground point genuinely outside it', async () => {
  const grid = {
    width: 3,
    height: 2,
    pixelInterpretation: 'point',
    affine: [0.1, 0, 0, 0, 0.1, 0]
  } as const;
  const geoid = {width: 2, height: 2, origin: [0, 0], spacing: [0.1, 0.1]} as const;
  const parameters = getGPURasterOrthorectificationParameterValues({
    model: constantCamera(4, 4),
    elevationGrid: grid,
    destinationGrid: grid,
    imageOrigin: IMAGE_ORIGIN
  });
  await withOrthorectification(
    'nearest',
    geoid,
    async run => {
      compare(await run({parameters}), [232, 232, NaN, 232, 232, NaN]);
    },
    {elevationGrid: grid, destinationGrid: grid}
  );
});

it.each([
  'uint32',
  'texture'
] as const)('calibrates a %s source and tests nodata in raw units', async inputKind => {
  const parameters = getGPURasterOrthorectificationParameterValues({
    model: constantCamera(4, 4),
    elevationGrid: ELEVATION_GRID,
    destinationGrid: DESTINATION_GRID,
    imageOrigin: IMAGE_ORIGIN
  });
  await withOrthorectification(
    'nearest',
    undefined,
    async run => {
      const image = new Float32Array(IMAGE);
      image[40] = 497; // Calibration produces 999, but only raw 999 is nodata.
      compare(
        await run({parameters, image}),
        Array.from({length: CELL_COUNT}, (_, cell) => (cell % 8 === 7 ? NaN : 999))
      );
      image[40] = 999;
      compare(await run({parameters, image}), Array(CELL_COUNT).fill(NaN));
    },
    {inputKind}
  );
});

it('retains the maximum cubic value at a pixel center and rejects a larger participating tap', async () => {
  const parameters = getGPURasterOrthorectificationParameterValues({
    model: constantCamera(4, 4),
    elevationGrid: ELEVATION_GRID,
    destinationGrid: DESTINATION_GRID,
    imageOrigin: IMAGE_ORIGIN
  });
  await withOrthorectification('cubic', undefined, async run => {
    const image = new Float32Array(IMAGE);
    image[40] = 2 ** 122;
    image[41] = 2 ** 123; // The neighbor's weight is exactly zero at the center.
    const boundary = await run({parameters, image});
    expect(boundary.values[11]).toBe(2 ** 122);
    expect(boundary.validity[11]).toBe(1);
    image[40] = 2 ** 123;
    const outsideLimit = await run({parameters, image});
    expect(outsideLimit.values[11]).toBeNaN();
    expect(outsideLimit.validity[11]).toBe(0);
  });
});

it('refuses uncovered geoid positions and keeps a subpixel displacement at full-image pixel 41004 on replay', async () => {
  const narrowGrid = {
    width: 2,
    height: 2,
    origin: [-120, 40 - 2 * DEGREE],
    spacing: [2 * DEGREE, 4 * DEGREE]
  } as const;
  await withOrthorectification('bilinear', narrowGrid, async run => {
    const actual = await run();
    compare(
      actual,
      computeFixtureReference('bilinear', {
        undulation: longitude => (longitude >= 0 && longitude <= 2 ? 12 : NaN)
      })
    );
    expect(actual.validity[10]).toBe(0);
    expect(actual.validity[11]).toBe(1);
    const zero = new Float64Array(20);
    const model = {
      ...CAMERA,
      lineNumerator: zero,
      sampleNumerator: zero,
      imageOffset: [IMAGE_ORIGIN[0] + 3.5, IMAGE_ORIGIN[1] + 4 + 2 ** -11] as const
    };
    const pack = (camera: typeof CAMERA) =>
      getGPURasterOrthorectificationParameterValues({
        model: camera,
        elevationGrid: ELEVATION_GRID,
        destinationGrid: DESTINATION_GRID,
        imageOrigin: IMAGE_ORIGIN
      });
    const displaced = await run({parameters: pack(model)});
    const expected = sampleRasterReference(
      IMAGE,
      undefined,
      IMAGE_WIDTH,
      IMAGE_HEIGHT,
      4 + 2 ** -11,
      3.5,
      'bilinear'
    );
    expect(Math.abs(displaced.values[11] - expected)).toBeLessThan(VALUE_TOLERANCE);
    expect(displaced.values[11] - 191).toBeGreaterThan(0.009);
    const pole = new Float64Array(20);
    pole[1] = 1; // Longitude zero makes the line denominator zero.
    const singular = await run({parameters: pack({...model, lineDenominator: pole})});
    expect(singular.validity[11]).toBe(0);
    expect(singular.values[11]).toBeNaN();
    expect(singular.validity[12]).toBe(1);
  });
});
