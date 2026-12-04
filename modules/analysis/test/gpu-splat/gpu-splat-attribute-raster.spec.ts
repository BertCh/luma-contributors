// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatCoverage,
  GPUSplatCrossSection,
  GPUSplatFrame,
  getGPUSplatCameraParameterValues,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {
  GPUSplatAttributeRaster,
  getGPUSplatAttributeRasterParameterValues,
  GPU_SPLAT_ATTRIBUTE_RASTER_NONFINITE_RESULT,
  GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE,
  GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE,
  type GPUSplatAttributeRasterProps
} from '../../src/splat-analysis/operations/gpu-splat-attribute-raster';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {compositeSplatImageOnCPU, computeSplatFrameOnCPU} from './reference/splat-reference';
import {
  packSplatTestScene,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TWO_SHEETS_SCENE,
  type PackedSplatTestScene
} from './reference/splat-test-scenes';
import {
  ATTRIBUTE_RASTER_CANCELLATION,
  ATTRIBUTE_RASTER_CORRECTION_RESIDUAL
} from './reference/splat-weighted-sum-oracle';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type ImageShape = {width: number; height: number; tileSize: number};
type Components = NonNullable<GPUSplatAttributeRasterProps['components']>;
const MISSING = 0xffffffff;
const OFFSET = 12;
const ONE_PIXEL = {width: 1, height: 1, tileSize: 1};
const SHEET_CAMERA = {
  ...SPLAT_TEST_PERSPECTIVE_CAMERA,
  principalPoint: [0.5, 0.5] as const
};
const CENTERED_SLICE: GPUSplatCamera = {
  kind: 'slice',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  principalPoint: [0.5, 0.5],
  pixelSize: [1, 1]
};
const CENTERED_ORTHOGRAPHIC: GPUSplatCamera = {
  ...CENTERED_SLICE,
  kind: 'orthographic',
  near: 0,
  far: 10
};

// Frame projection and compositing are float32 on the GPU and float64 in the reference.
const ABSOLUTE_TOLERANCE = 2e-5;
const RELATIVE_TOLERANCE = 2e-5;

function expectFloat(actual: number, expected: number, label: string) {
  const message = `${label}: got ${actual}, expected ${expected}`;
  expect(Number.isFinite(actual), message).toBe(true);
  expect(Math.abs(actual - expected), message).toBeLessThanOrEqual(
    ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * Math.abs(expected)
  );
}

async function makeAttributeFixture(): Promise<Fixture> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const gpu = device.handle;
  return {
    ...fixture,
    async run(repetitions) {
      const pendingErrors: Promise<GPUError | null>[] = [];
      const popErrorScope = gpu.popErrorScope.bind(gpu);
      // Include the runtime's nested scopes so rejected pipelines fail before buffer assertions.
      const spy = vi.spyOn(gpu, 'popErrorScope').mockImplementation(() => {
        const pending = popErrorScope();
        pendingErrors.push(pending);
        return pending;
      });
      gpu.pushErrorScope('internal');
      gpu.pushErrorScope('validation');
      try {
        await fixture.run(repetitions);
      } finally {
        void gpu.popErrorScope();
        void gpu.popErrorScope();
        spy.mockRestore();
      }
      const errors = (await Promise.all(pendingErrors)).flatMap(error =>
        error ? [error.message.replaceAll('\n', ' ')] : []
      );
      expect(errors, errors[0] ?? 'attribute WebGPU submission').toEqual([]);
    }
  };
}

function makePackedView<Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4'>(
  fixture: Fixture,
  format: Format,
  components: Components,
  data: Float32Array
) {
  const storage = fixture.view(
    'float32',
    data.length === 0 ? new Float32Array(components) : data,
    OFFSET
  );
  return {
    buffer: storage.buffer,
    view: fixture.graph.createDataView(storage.view.buffer, {
      format,
      length: data.length / components,
      byteOffset: OFFSET
    })
  };
}

function makeCenteredScene(
  opacities: number[],
  depths = opacities.map(() => 0),
  semanticIds = opacities.map(() => 9)
) {
  return packSplatTestScene({
    positions: depths.flatMap(depth => [0, 0, depth]),
    scales: opacities.flatMap(() => [1, 1, 1]),
    rotations: opacities.flatMap(() => [1, 0, 0, 0]),
    opacities,
    semanticIds
  });
}

function addFrame(
  fixture: Fixture,
  scene: PackedSplatTestScene,
  camera: GPUSplatCamera,
  image: ImageShape,
  pairCapacity = scene.opacities.length *
    getSplatTileLayout(image.width, image.height, image.tileSize).tileCount
) {
  const {view, graph} = fixture;
  const rowCount = scene.opacities.length;
  const tileCount = getSplatTileLayout(image.width, image.height, image.tileSize).tileCount;
  const mask = view('uint32', scene.mask ?? new Uint32Array(rowCount).fill(1), OFFSET);
  const opacities = view('float32', scene.opacities, OFFSET);
  const semanticIds = view(
    'uint32',
    scene.semanticIds ?? new Uint32Array(rowCount).fill(MISSING),
    OFFSET
  );
  const sceneViews = {
    positions: view('float32x3', scene.positions, OFFSET).view,
    scales: view('float32x3', scene.scales, OFFSET).view,
    rotations: makePackedView(fixture, 'float32x4', 4, scene.rotations).view,
    opacities: opacities.view,
    mask: mask.view,
    semanticIds: semanticIds.view
  };
  const frame = new GPUSplatFrame({
    ...image,
    id: `frame-${pairCapacity}`,
    cameraKind: camera.kind,
    cameraParameters: view('float32', getGPUSplatCameraParameterValues(camera), OFFSET).view,
    scene: sceneViews,
    output: {
      records: view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE), OFFSET)
        .view,
      sceneRows: view('uint32', new Uint32Array(pairCapacity), OFFSET).view,
      tileOffsets: view('uint32', new Uint32Array(tileCount + 1), OFFSET).view,
      status: {
        count: view('uint32', new Uint32Array(1), OFFSET).view,
        requiredCount: view('uint32', new Uint32Array(1), OFFSET).view,
        overflow: view('uint32', new Uint32Array(1), OFFSET).view
      }
    }
  });
  graph.add(frame);
  return {frame: frame.port, scene: sceneViews, semanticIds, mask, opacities};
}

function addCoverage(
  fixture: Fixture,
  frame: ReturnType<typeof addFrame>['frame'],
  minimumOpacity: number
) {
  const opacity = fixture.view('float32', Float32Array.of(NaN), OFFSET);
  const alphaSum = fixture.view('float32', Float32Array.of(NaN), OFFSET);
  const validity = fixture.view('uint32', Uint32Array.of(123), OFFSET);
  const candidateOverflow = fixture.view('uint32', Uint32Array.of(123), OFFSET);
  fixture.graph.add(
    new GPUSplatCoverage({
      frame,
      minimumOpacity,
      output: {
        opacity: opacity.view,
        alphaSum: alphaSum.view,
        validity: validity.view,
        status: {candidateOverflow: candidateOverflow.view}
      }
    })
  );
  return {opacity, alphaSum, validity};
}

function addRaster(
  fixture: Fixture,
  frame: ReturnType<typeof addFrame>,
  data: Float32Array,
  options: {
    id?: string;
    components?: Components;
    normalization?: GPUSplatAttributeRasterProps['normalization'];
    maximumTileSplats?: number;
    minimumAlpha?: number;
    minimumOpacity?: number;
    publishRows?: boolean;
    publishConfidence?: boolean;
    literalThresholds?: boolean;
  } = {}
) {
  const {
    id,
    components = 1,
    normalization,
    maximumTileSplats,
    publishRows = true,
    publishConfidence = true
  } = options;
  const {graph, view} = fixture;
  const pixels = frame.frame.width * frame.frame.height;
  const format = (['float32', 'float32x2', 'float32x3', 'float32x4'] as const)[components - 1];
  const attribute = makePackedView(fixture, format, components, data);
  const values = makePackedView(
    fixture,
    format,
    components,
    new Float32Array(pixels * components).fill(NaN)
  );
  const parameters = view('float32', getGPUSplatAttributeRasterParameterValues(options), OFFSET);
  const winner = view('uint32', new Uint32Array(pixels).fill(123), OFFSET);
  const semantic = view('uint32', new Uint32Array(pixels).fill(123), OFFSET);
  const confidence = view('float32', new Float32Array(pixels).fill(NaN), OFFSET);
  const validity = view('uint32', new Uint32Array(pixels).fill(123), OFFSET);
  const valueValidity = view('uint32', new Uint32Array(pixels).fill(123), OFFSET);
  const overflow = view('uint32', new Uint32Array([123]), OFFSET);
  graph.add(
    new GPUSplatAttributeRaster({
      id,
      frame: frame.frame,
      scene: {semanticIds: frame.semanticIds.view},
      attribute: attribute.view,
      components,
      normalization,
      maximumTileSplats,
      minimumAlpha: options.minimumAlpha,
      minimumOpacity: options.minimumOpacity,
      parameters: options.literalThresholds ? undefined : parameters.view,
      output: {
        values: values.view,
        valueValidity: valueValidity.view,
        dominantRows: publishRows ? winner.view : undefined,
        dominantSemanticIds: semantic.view,
        semanticWeight: publishConfidence ? confidence.view : undefined,
        validity: validity.view,
        status: {candidateOverflow: overflow.view}
      }
    })
  );
  return {
    attribute: attribute.buffer,
    parameters: parameters.buffer,
    async read() {
      const [
        valueWords,
        winnerWords,
        semanticWords,
        confidenceWords,
        validityWords,
        valueValidityWords,
        overflowWords
      ] = await Promise.all([
        readFloats(values.buffer, OFFSET),
        readIntegers(winner.buffer, OFFSET),
        readIntegers(semantic.buffer, OFFSET),
        readFloats(confidence.buffer, OFFSET),
        readIntegers(validity.buffer, OFFSET),
        readIntegers(valueValidity.buffer, OFFSET),
        readIntegers(overflow.buffer, OFFSET)
      ]);
      return {
        values: valueWords,
        rows: winnerWords,
        semantic: semanticWords,
        confidence: confidenceWords,
        validity: validityWords,
        valueValidity: valueValidityWords,
        overflow: overflowWords
      };
    }
  };
}

it('blends four-component sheets, picks by weight and replays changed attributes and opacity', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = packSplatTestScene({...SPLAT_TEST_TWO_SHEETS_SCENE, semanticIds: [9, 7]});
    const source = addFrame(fixture, scene, SHEET_CAMERA, ONE_PIXEL);
    const back = [20, 7, -2, 80];
    const front = [10, 2, 0, 40];
    const attributes = new Float32Array([...back, ...front]);
    const normalized = addRaster(fixture, source, attributes, {id: 'normalized', components: 4});
    const premultiplied = addRaster(fixture, source, attributes, {
      id: 'premultiplied',
      components: 4,
      normalization: 'none',
      publishRows: false
    });
    await fixture.run();
    const mean = await normalized.read();
    const sum = await premultiplied.read();
    for (let component = 0; component < 4; component++) {
      const weighted = 0.4 * front[component] + 0.54 * back[component];
      expectFloat(mean.values[component], weighted / 0.94, `normalized component ${component}`);
      expectFloat(sum.values[component], weighted, `premultiplied component ${component}`);
    }
    // A front-most-row implementation picks row 1. The back sheet contributes 0.54 versus 0.4.
    expect(mean.rows, 'dominant row at front alpha 0.4').toEqual([0]);
    for (const result of [mean, sum]) {
      expect(result.semantic, 'dominant class at front alpha 0.4').toEqual([9]);
      expectFloat(result.confidence[0], 0.54 / 0.94, 'class 9 confidence');
      expect(result.validity).toEqual([1]);
      expect(result.overflow).toEqual([0]);
    }
    // Only the front row has a nonfinite component. Its full tuple is skipped, but it still
    // attenuates the back row and wins the pick at alpha 0.6 (back weight is 0.36).
    source.opacities.buffer.write(new Float32Array([0.9, 0.6]), OFFSET);
    attributes[4] = NaN;
    normalized.attribute.write(attributes, OFFSET);
    premultiplied.attribute.write(attributes, OFFSET);
    await fixture.run();
    const replayMean = await normalized.read();
    const replaySum = await premultiplied.read();
    expect(replayMean.rows, 'dominant row at front alpha 0.6').toEqual([1]);
    for (const result of [replayMean, replaySum]) {
      expect(result.semantic, 'the NaN row still wins the class').toEqual([7]);
      expectFloat(result.confidence[0], 0.6 / 0.96, 'class 7 confidence');
      expect(result.validity).toEqual([1 | GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE]);
      expect(result.overflow).toEqual([0]);
    }
    for (let component = 0; component < 4; component++) {
      expectFloat(
        replayMean.values[component],
        back[component],
        `finite mean component ${component}`
      );
      expectFloat(
        replaySum.values[component],
        0.36 * back[component],
        `attenuated component ${component}`
      );
    }
    source.semanticIds.buffer.write(new Uint32Array([9, MISSING]), OFFSET);
    await fixture.run();
    const unclassified = await normalized.read();
    expect(unclassified.rows, 'a winning row can have no class').toEqual([1]);
    expect(unclassified.semantic).toEqual([MISSING]);
    expect(unclassified.confidence).toEqual([0]);

    normalized.parameters.write(
      getGPUSplatAttributeRasterParameterValues({minimumOpacity: 0.97}),
      OFFSET
    );
    await fixture.run();
    const invalid = await normalized.read();
    expect(invalid.validity).toEqual([0]);
    expect(invalid.rows).toEqual([MISSING]);
    expect(invalid.semantic).toEqual([MISSING]);
    expect(invalid.confidence).toEqual([0]);
    expect(invalid.values).toEqual([0, 0, 0, 0]);
    expect(invalid.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

const principalPoint = [3.5, 2.5] as const;
const CAMERA_CASES: GPUSplatCamera[] = [
  {...SHEET_CAMERA, principalPoint, focalLength: [3, 3]},
  {
    kind: 'orthographic',
    viewMatrix: SHEET_CAMERA.viewMatrix,
    principalPoint,
    pixelSize: [0.4, 0.4],
    near: 0,
    far: 5
  },
  {kind: 'slice', viewMatrix: SHEET_CAMERA.viewMatrix, principalPoint, pixelSize: [0.4, 0.4]}
];

it.each(CAMERA_CASES)('matches float64 contribution lists for $kind', async camera => {
  const fixture = await makeAttributeFixture();
  try {
    const image = {width: 7, height: 5, tileSize: 2};
    const scene = packSplatTestScene({
      positions: [0, 0.61, 0, -0.16, 0.4, 0.12, 0.33, 0.92, -0.24, 0, 0.5, 0, NaN, 0.5, 0],
      scales: [0.43, 0.5, 0.41, 0.28, 0.53, 0.29, 0.32, 0.5, 0.11, 0.4, 0.4, 0.4, 1, 1, 1],
      rotations: [
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        Math.cos(0.27),
        0,
        Math.sin(0.27),
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      opacities: [0.77, 0.31, 0.58, 0.99, 0.9],
      semanticIds: [9, 7, 9, 8, 8],
      mask: [1, 1, 1, 0, 1]
    });
    const attributes = new Float32Array([-3, 8, 5, -4, 12, 1, 100, 100, 100, 100]);
    const minimumAlpha = 0.05;
    const minimumOpacity = 0.23;
    const source = addFrame(fixture, scene, camera, image);
    const raster = addRaster(fixture, source, attributes, {
      components: 2,
      minimumAlpha,
      minimumOpacity
    });
    const expected = compositeSplatImageOnCPU(computeSplatFrameOnCPU(scene, camera, image), {
      minimumAlpha
    });
    await fixture.run();
    const actual = await raster.read();
    for (const [pixel, {opacity, contributions}] of expected.entries()) {
      const label = `${camera.kind} pixel ${pixel}, opacity ${opacity}, rows ${JSON.stringify(contributions)}`;
      const valid = opacity >= minimumOpacity;
      const ranked = [...contributions].sort(
        (first, second) =>
          second.weight - first.weight ||
          (camera.kind === 'slice'
            ? Math.abs(first.depth) - Math.abs(second.depth)
            : first.depth - second.depth) ||
          first.row - second.row
      );
      const dominantRow = valid ? (ranked[0]?.row ?? MISSING) : MISSING;
      const semantic = scene.semanticIds?.[dominantRow] ?? MISSING;
      const totalWeight = contributions.reduce((sum, {weight}) => sum + weight, 0);
      const semanticWeight = contributions.reduce(
        (sum, {weight, row}) => sum + (scene.semanticIds?.[row] === semantic ? weight : 0),
        0
      );
      expect(actual.validity[pixel], label).toBe(Number(valid));
      expect(actual.valueValidity[pixel], label).toBe(Number(valid));
      expect(actual.rows[pixel], label).toBe(dominantRow);
      expect(actual.semantic[pixel], label).toBe(semantic);
      expectFloat(
        actual.confidence[pixel],
        semantic === MISSING ? 0 : semanticWeight / totalWeight,
        `${label} confidence`
      );
      for (let component = 0; component < 2; component++) {
        const valueSum = contributions.reduce(
          (sum, {weight, row}) => sum + weight * attributes[row * 2 + component],
          0
        );
        expectFloat(
          actual.values[pixel * 2 + component],
          valid ? valueSum / totalWeight : 0,
          `${label} component ${component}`
        );
      }
    }
    expect(actual.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {depths: [0.5, -0.5, -1], scales: [1, 1, 2], winner: 0},
  {depths: [-1, -0.5, 0.5], scales: [2, 1, 1], winner: 1}
])('breaks equal slice weights by plane distance then row ($depths)', async ({
  depths,
  scales,
  winner
}) => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = packSplatTestScene({
      positions: depths.flatMap(depth => [0, 0, depth]),
      scales: scales.flatMap(scale => [scale, scale, scale]),
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.7, 0.7, 0.7],
      semanticIds: [11, 12, 13]
    });
    const source = addFrame(fixture, scene, CENTERED_SLICE, ONE_PIXEL);
    const raster = addRaster(fixture, source, new Float32Array([3, 6, 9]), {
      publishConfidence: false
    });
    await fixture.run();
    const result = await raster.read();
    // Every alpha is 0.7 exp(-1/8). In the second permutation, lowest-row-only picks 0
    // and last-on-tie picks 2. Row 1 wins by distance to the plane and then row index.
    expect(result.rows, `dominant row for depths ${depths}`).toEqual([winner]);
    expect(result.semantic, `dominant class for depths ${depths}`).toEqual([11 + winner]);
    expectFloat(result.values[0], 6, 'mean of three equal slice weights');
    expect(result.validity).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('preserves a signed sub-ULP slice residual in both normalization modes', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = makeCenteredScene([0.5, 0.5, 0.5]);
    const source = addFrame(fixture, scene, CENTERED_SLICE, ONE_PIXEL);
    const attributes = new Float32Array([8192, 1 / 2048, -8192]);
    const mean = addRaster(fixture, source, attributes, {id: 'signed-mean'});
    const sum = addRaster(fixture, source, attributes, {id: 'signed-sum', normalization: 'none'});
    await fixture.run();
    const meanResult = await mean.read();
    const sumResult = await sum.read();
    // Plain float32 addition drops 1/4096 when adding it to 4096, then returns zero.
    const residual = 1 / 4096;
    expect(sumResult.values, 'signed premultiplied sum').toEqual([residual]);
    const expectedMean = residual / 1.5;
    expect(Number.isFinite(meanResult.values[0]), 'signed mean must be finite').toBe(true);
    // Absolute tolerance 2e-10 allows float32 division rounding and detects a lost residual.
    expect(
      Math.abs(meanResult.values[0] - expectedMean),
      `signed mean ${meanResult.values[0]}`
    ).toBeLessThanOrEqual(2e-10);
    expect(meanResult.validity).toEqual([1]);
    expect(sumResult.validity).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('accumulates signed attributes in front-to-back order before final normalization', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const {attributes, mean, premultiplied, opacity} = ATTRIBUTE_RASTER_CANCELLATION;
    const source = addFrame(
      fixture,
      makeCenteredScene(
        attributes.map(() => 0.5),
        attributes.map((_, row) => row + 1)
      ),
      CENTERED_ORTHOGRAPHIC,
      ONE_PIXEL
    );
    const coverage = addCoverage(fixture, source.frame, 0);
    const ordinary = [5, 2, 4, 4, 4];
    const input = Float32Array.from(
      attributes.flatMap((attribute, row) => [attribute, -attribute, ordinary[row], 0])
    );
    const normalized = addRaster(fixture, source, input, {
      id: 'ordered-normalized',
      components: 4
    });
    const sum = addRaster(fixture, source, input, {
      id: 'ordered-premultiplied',
      components: 4,
      normalization: 'none'
    });
    const status = {
      rows: [0],
      semantic: [9],
      confidence: [1],
      validity: [1],
      valueValidity: [1],
      overflow: [0]
    };
    await fixture.run();

    // The first two weighted attributes are +2^110 and -2^110. The next three
    // give 1 + 2^25 - 2^25. The third component has an ordinary exact mean of four.
    expect(await normalized.read()).toEqual({...status, values: [mean, -mean, 4, 0]});
    expect(await sum.read()).toEqual({
      ...status,
      values: [premultiplied, -premultiplied, 31 / 8, 0]
    });

    // Replay with ordinary signed data. Compare exact float32 values and all status words.
    const ordinaryInput = Float32Array.from(ordinary.flatMap(value => [value, -value, 0, 8]));
    normalized.attribute.write(ordinaryInput, OFFSET);
    sum.attribute.write(ordinaryInput, OFFSET);
    await fixture.run();
    expect(await normalized.read()).toEqual({...status, values: [4, -4, 0, 8]});
    expect(await sum.read()).toEqual({...status, values: [31 / 8, -31 / 8, 0, 31 / 4]});
    expect(await readFloats(coverage.opacity.buffer, OFFSET)).toEqual([opacity]);
    expect(await readFloats(coverage.alphaSum.buffer, OFFSET)).toEqual([2.5]);
    expect(await readIntegers(coverage.validity.buffer, OFFSET)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('keeps the residual when an extreme blend rounds its primary correction', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const {attributes, mean, premultiplied} = ATTRIBUTE_RASTER_CORRECTION_RESIDUAL;
    const source = addFrame(
      fixture,
      makeCenteredScene(
        attributes.map(() => 0.5),
        attributes.map((_, row) => row + 1)
      ),
      CENTERED_ORTHOGRAPHIC,
      ONE_PIXEL
    );
    const data = Float32Array.from(attributes);
    const normalized = addRaster(fixture, source, data, {id: 'correction-limit-normalized'});
    const sum = addRaster(fixture, source, data, {
      id: 'correction-limit-premultiplied',
      normalization: 'none'
    });
    await fixture.run();

    // While the high word holds 2^111, the primary correction rounds 1 + 2^25 to
    // 2^25. The second correction retains 1 after the two larger terms cancel.
    for (const [raster, expected] of [
      [normalized, mean],
      [sum, premultiplied]
    ] as const) {
      const result = await raster.read();
      expect(result.values).toEqual([expected]);
      expect(result.validity).toEqual([1]);
      expect(result.valueValidity).toEqual([1]);
      expect(result.overflow).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves an exactly constant height across a full 4096-row slice walk', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const count = 4096;
    const scene = makeCenteredScene(new Array<number>(count).fill(0.7));
    const source = addFrame(fixture, scene, CENTERED_SLICE, ONE_PIXEL);
    const raster = addRaster(fixture, source, new Float32Array(count).fill(2000), {
      publishConfidence: false
    });
    await fixture.run();
    const result = await raster.read();
    // A direct float32 weighted sum and denominator drift to about 2000.081.
    expect(result.values, 'a normalized mean of a constant must be exactly 2000').toEqual([2000]);
    expect(result.validity).toEqual([1]);
    expect(result.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('normalizes large slice attributes before restoring their magnitude', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = makeCenteredScene([0.75, 0.75, 0.75]);
    const source = addFrame(fixture, scene, CENTERED_SLICE, ONE_PIXEL);
    const largeValue = 2 ** 127;
    const attributes = new Float32Array(3).fill(largeValue);
    const mean = addRaster(fixture, source, attributes, {id: 'large-mean'});
    const sum = addRaster(fixture, source, attributes, {id: 'large-sum', normalization: 'none'});
    await fixture.run();
    const normalized = await mean.read();
    const premultiplied = await sum.read();
    // The exact mean fits float32, but the unnormalized sum (2.25 * 2^127) does not.
    expect(normalized.values, 'finite mean of three 2^127 attributes').toEqual([largeValue]);
    expect(normalized.validity).toEqual([1]);
    expect(normalized.valueValidity).toEqual([1]);
    expect(premultiplied.values, 'unrepresentable premultiplied value gets a zero fill').toEqual([
      0
    ]);
    expect(premultiplied.validity).toEqual([1 | GPU_SPLAT_ATTRIBUTE_RASTER_NONFINITE_RESULT]);
    expect(premultiplied.valueValidity).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses transmittance to distinguish an opacity just below the cutoff from equality', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const source = addFrame(
      fixture,
      makeCenteredScene([0.75, 0.75 - 2 ** -24], [2, 5]),
      CENTERED_ORTHOGRAPHIC,
      ONE_PIXEL
    );
    const coverage = addCoverage(fixture, source.frame, 0.9375);
    const raster = addRaster(fixture, source, new Float32Array([10, 20]), {
      minimumOpacity: 0.9375,
      literalThresholds: true
    });
    const alphaFiltered = addRaster(fixture, source, new Float32Array([10, 20]), {
      id: 'literal-alpha-filter',
      minimumAlpha: 0.75,
      minimumOpacity: 0.7,
      literalThresholds: true
    });
    await fixture.run();
    // True opacity is 0.9374999850988388, which rounds up to the threshold in float32.
    expect(await raster.read(), 'true opacity is below 0.9375').toEqual({
      values: [0],
      rows: [MISSING],
      semantic: [MISSING],
      confidence: [0],
      validity: [0],
      valueValidity: [0],
      overflow: [0]
    });
    expect(await readFloats(coverage.opacity.buffer, OFFSET)).toEqual([0.9375]);
    expect(await readIntegers(coverage.validity.buffer, OFFSET)).toEqual([0]);
    const firstOnly = await alphaFiltered.read();
    expect(firstOnly.validity, 'the first row alone meets minimum opacity 0.7').toEqual([1]);
    expect(firstOnly.values, 'the second alpha is below the literal cutoff 0.75').toEqual([10]);
    source.opacities.buffer.write(new Float32Array([0.75, 0.75]), OFFSET);
    await fixture.run();
    const equal = await raster.read();
    expect(equal.validity, 'exact opacity 0.9375 meets the cutoff').toEqual([1]);
    expect(equal.valueValidity).toEqual([1]);
    expect(equal.rows).toEqual([0]);
    expect(await readIntegers(coverage.validity.buffer, OFFSET)).toEqual([1]);
    const both = await alphaFiltered.read();
    // Equality admits the second row with weight (1 - 0.75) * 0.75 = 0.1875.
    expectFloat(both.values[0], (0.75 * 10 + 0.1875 * 20) / 0.9375, 'literal alpha equality');
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'two float32 0.6 alphas', alphas: [0.6, 0.6], minimumOpacity: 0.8400000333786011},
  {name: 'a rounded transmittance tie', alphas: [0.25, 0.4], minimumOpacity: Math.fround(0.55)}
])('agrees with Coverage just below the opacity cutoff for $name', async ({
  alphas,
  minimumOpacity
}) => {
  const fixture = await makeAttributeFixture();
  try {
    const amplitudes = alphas.map(Math.fround);
    const exactOpacity = 1 - (1 - amplitudes[0]) * (1 - amplitudes[1]);
    expect(exactOpacity).toBeLessThan(minimumOpacity);
    expect(Math.fround(exactOpacity)).toBe(minimumOpacity);
    const source = addFrame(
      fixture,
      makeCenteredScene(amplitudes, [2, 2]),
      CENTERED_ORTHOGRAPHIC,
      ONE_PIXEL
    );
    const coverage = addCoverage(fixture, source.frame, minimumOpacity);
    const raster = addRaster(fixture, source, Float32Array.of(10, 20), {minimumOpacity});
    await fixture.run();
    expect(await readFloats(coverage.opacity.buffer, OFFSET)).toEqual([minimumOpacity]);
    const result = await raster.read();
    expect(result.validity).toEqual([0]);
    expect(result.rows).toEqual([MISSING]);
    expect(result.valueValidity).toEqual([0]);
    expect(await readIntegers(coverage.validity.buffer, OFFSET)).toEqual(result.validity);
  } finally {
    fixture.destroy();
  }
});

it('selects the rear class when its weight is greater by a float32 residual', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const rearAlpha = Math.fround(1 / 3);
    const rearWeight = 0.75 * rearAlpha;
    expect(rearWeight).toBeGreaterThan(0.25);
    expect(Math.fround(rearWeight)).toBe(0.25);
    const source = addFrame(
      fixture,
      makeCenteredScene([0.25, rearAlpha], [2, 5], [7, 9]),
      CENTERED_ORTHOGRAPHIC,
      ONE_PIXEL
    );
    const raster = addRaster(fixture, source, Float32Array.of(10, 20));
    await fixture.run();
    const result = await raster.read();
    expect(result.rows).toEqual([1]);
    expect(result.semantic).toEqual([9]);
    expectFloat(result.confidence[0], rearWeight / (0.25 + rearWeight), 'rear class confidence');
  } finally {
    fixture.destroy();
  }
});

it('distinguishes capped slice dominance from uncapped field dominance', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const source = addFrame(
      fixture,
      makeCenteredScene([0.995, 1], [0, 0], [7, 9]),
      CENTERED_SLICE,
      ONE_PIXEL
    );
    const coverage = addCoverage(fixture, source.frame, 0);
    const raster = addRaster(fixture, source, Float32Array.of(10, 20), {
      minimumAlpha: 0,
      minimumOpacity: 0
    });
    const {graph, view} = fixture;
    const fieldDensity = view('float32', Float32Array.of(NaN), OFFSET);
    const fieldRow = view('uint32', Uint32Array.of(123), OFFSET);
    const fieldClass = view('uint32', Uint32Array.of(123), OFFSET);
    graph.add(
      new GPUSplatCrossSection({
        frame: source.frame,
        scene: source.scene,
        output: {
          fieldDensity: fieldDensity.view,
          occupancy: view('float32', Float32Array.of(NaN), OFFSET).view,
          validity: view('uint32', Uint32Array.of(123), OFFSET).view,
          dominantFieldRows: fieldRow.view,
          dominantFieldSemanticIds: fieldClass.view,
          status: {candidateOverflow: view('uint32', Uint32Array.of(123), OFFSET).view}
        }
      })
    );
    await fixture.run();
    const capped = await raster.read();
    expect(capped.rows).toEqual([0]);
    expect(capped.semantic).toEqual([7]);
    expect(await readIntegers(fieldRow.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(fieldClass.buffer, OFFSET)).toEqual([9]);

    source.opacities.buffer.write(Float32Array.of(0, 1), OFFSET);
    await fixture.run();
    expect(await readFloats(coverage.alphaSum.buffer, OFFSET)).toEqual([Math.fround(0.99)]);
    expect(await readFloats(fieldDensity.buffer, OFFSET)).toEqual([1]);
    expect((await raster.read()).valueValidity).toEqual([1]);

    source.opacities.buffer.write(Float32Array.of(0, 0), OFFSET);
    await fixture.run();
    const empty = await raster.read();
    expect(empty.validity).toEqual([0]);
    expect(empty.valueValidity).toEqual([0]);
    expect(empty.rows).toEqual([MISSING]);
    expect(empty.semantic).toEqual([MISSING]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  4, 64
])('shares the unreachable opacity cutoff of one for %i capped slice rows', async count => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = makeCenteredScene(new Array<number>(count).fill(1));
    const source = addFrame(fixture, scene, CENTERED_SLICE, ONE_PIXEL);
    const coverage = addCoverage(fixture, source.frame, 1);
    const {graph, view} = fixture;
    const fieldDensity = view('float32', Float32Array.of(NaN), OFFSET);
    const sectionValidity = view('uint32', Uint32Array.of(123), OFFSET);
    graph.add(
      new GPUSplatCrossSection({
        frame: source.frame,
        minimumOpacity: 1,
        output: {
          fieldDensity: fieldDensity.view,
          occupancy: view('float32', Float32Array.of(NaN), OFFSET).view,
          validity: sectionValidity.view,
          status: {candidateOverflow: view('uint32', Uint32Array.of(123), OFFSET).view}
        }
      })
    );
    const raster = addRaster(fixture, source, new Float32Array(count).fill(10), {
      minimumOpacity: 1
    });
    await fixture.run();
    // Four capped alphas round opacity up to 1. With 64, even the transmittance underflows.
    expect(await readFloats(coverage.opacity.buffer, OFFSET)).toEqual([1]);
    expect(await readIntegers(coverage.validity.buffer, OFFSET), 'Coverage validity').toEqual([0]);
    expect(await readIntegers(sectionValidity.buffer, OFFSET), 'CrossSection validity').toEqual([
      0
    ]);
    expect(
      await readFloats(fieldDensity.buffer, OFFSET),
      'invalid CrossSection field density'
    ).toEqual([0]);
    expect(await raster.read(), `finite capped walk of ${count} rows`).toEqual({
      values: [0],
      rows: [MISSING],
      semantic: [MISSING],
      confidence: [0],
      validity: [0],
      valueValidity: [0],
      overflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});

it('skips a trailing NaN in a packed triple and distinguishes a missing value from measured zero', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = packSplatTestScene({...SPLAT_TEST_TWO_SHEETS_SCENE, semanticIds: [9, 7]});
    const source = addFrame(fixture, scene, SHEET_CAMERA, ONE_PIXEL);
    const attributes = new Float32Array([20, 7, -2, 10, 2, NaN]);
    const mean = addRaster(fixture, source, attributes, {id: 'triple-mean', components: 3});
    const sum = addRaster(fixture, source, attributes, {
      id: 'triple-sum',
      components: 3,
      normalization: 'none'
    });
    await fixture.run();
    const normalized = await mean.read();
    const premultiplied = await sum.read();
    expect(normalized.values).toEqual([20, 7, -2]);
    expect(normalized.validity).toEqual([1 | GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE]);
    expect(premultiplied.validity).toEqual(normalized.validity);
    expect(normalized.valueValidity).toEqual([1]);
    expect(premultiplied.valueValidity).toEqual([1]);
    for (const [component, value] of [20, 7, -2].entries()) {
      expectFloat(
        premultiplied.values[component],
        0.54 * value,
        `premultiplied triple component ${component}`
      );
    }
    attributes[2] = NaN;
    mean.attribute.write(attributes, OFFSET);
    await fixture.run();
    const missing = await mean.read();
    expect(missing.values).toEqual([0, 0, 0]);
    expect(missing.validity).toEqual([
      1 |
        GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE |
        GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE
    ]);
    expect(missing.valueValidity).toEqual([0]);
    mean.attribute.write(new Float32Array([0, 0, 0, 10, 2, NaN]), OFFSET);
    await fixture.run();
    const measured = await mean.read();
    expect(measured.values).toEqual([0, 0, 0]);
    expect(measured.validity).toEqual([1 | GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE]);
    expect(measured.valueValidity).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('marks a one-cell zone with only a missing attribute as having no usable value', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const source = addFrame(fixture, makeCenteredScene([0.5]), CENTERED_SLICE, ONE_PIXEL);
    const raster = addRaster(fixture, source, Float32Array.of(NaN));
    await fixture.run();
    const missing = await raster.read();
    expect(missing.values).toEqual([0]);
    expect(missing.validity, 'opacity is valid, but the value mask must reject this fill').toEqual([
      1 |
        GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE |
        GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE
    ]);
    expect(missing.valueValidity).toEqual([0]);
    expect(missing.rows).toEqual([0]);
    expect(missing.semantic).toEqual([9]);
    raster.attribute.write(Float32Array.of(0), OFFSET);
    await fixture.run();
    const measured = await raster.read();
    expect(measured.values).toEqual([0]);
    expect(measured.valueValidity).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('publishes empty fills and replays frame loss and tile truncation independently', async () => {
  const fixture = await makeAttributeFixture();
  try {
    const scene = packSplatTestScene({...SPLAT_TEST_TWO_SHEETS_SCENE, semanticIds: [9, 7]});
    const truncated = addFrame(fixture, scene, SHEET_CAMERA, ONE_PIXEL, 1);
    const full = addFrame(fixture, scene, SHEET_CAMERA, ONE_PIXEL, 2);
    const empty = addFrame(
      fixture,
      packSplatTestScene(SPLAT_TEST_EMPTY_SCENE),
      SHEET_CAMERA,
      ONE_PIXEL,
      0
    );
    const truncatedRaster = addRaster(fixture, truncated, new Float32Array([20, 10]), {
      id: 'truncated-frame',
      maximumTileSplats: 2
    });
    const cappedRaster = addRaster(fixture, full, new Float32Array([20, 10]), {
      id: 'capped-tile',
      maximumTileSplats: 1
    });
    const emptyRaster = addRaster(fixture, empty, new Float32Array(), {id: 'empty-frame'});
    await fixture.run();
    const dropped = await truncatedRaster.read();
    const capped = await cappedRaster.read();
    expect(dropped.overflow, 'frame capacity only').toEqual([1]);
    expect(capped.overflow, 'pixel traversal capacity only').toEqual([1]);
    expect(dropped.rows, 'frame keeps row zero before depth sorting').toEqual([0]);
    expect(capped.rows, 'tile cap keeps the nearer row').toEqual([1]);
    const emptyFill = {
      values: [0],
      rows: [MISSING],
      semantic: [MISSING],
      confidence: [0],
      validity: [0],
      valueValidity: [0],
      overflow: [0]
    };
    expect(await emptyRaster.read()).toEqual(emptyFill);
    for (const {mask} of [full, truncated]) mask.buffer.write(new Uint32Array([0, 1]), OFFSET);
    for (const {parameters} of [truncatedRaster, cappedRaster]) {
      parameters.write(getGPUSplatAttributeRasterParameterValues({minimumAlpha: 0.5}), OFFSET);
    }
    await fixture.run();
    expect(await truncatedRaster.read(), 'frame loss reset').toEqual(emptyFill);
    expect(await cappedRaster.read(), 'tile loss reset').toEqual(emptyFill);
  } finally {
    fixture.destroy();
  }
});
