// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {Texture} from '@luma.gl/core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPURasterTileReprojection,
  type GPURasterTileReprojectionProps,
  type GPURasterReprojectionSourceTile
} from '../../src/raster-analysis/gpu-raster-tile-reprojection';
import {getGPURasterReprojectionParameterValues} from '../../src/raster-analysis/gpu-raster-reprojection';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import reference from '../oracles/raster-tile-reprojection.json';

const sourceGrid = {
  width: 4,
  height: 2,
  affine: [1, 0, 0, 0, -1, 2] as const,
  pixelInterpretation: 'area' as const
};

it.each([
  'uint32',
  'sint32'
] as const)('reuses the native %s mosaic, including invalid raw labels on repeat encodes', async format => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = {
    width: 6,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0] as const,
    pixelInterpretation: 'point' as const
  };
  const nativeLimit = format === 'uint32' ? 0xffffffff : -2147483648;
  const nativeArray = (values: number[]) =>
    format === 'uint32' ? Uint32Array.from(values) : Int32Array.from(values);
  const base = createInputBuffer(device, nativeArray([nativeLimit, 10, 20, 30]));
  const overlap = createInputBuffer(device, nativeArray([7, 9]));
  const mask = createInputBuffer(device, Uint32Array.of(0, 9));
  const textureFormat = format === 'uint32' ? 'r32uint' : 'r32sint';
  const texture = device.createTexture({
    width: 2,
    height: 1,
    format: textureFormat,
    usage: Texture.SAMPLE | Texture.COPY_DST
  });
  texture.writeData(nativeArray([9, 0x01000001]));
  const parameters = createInputBuffer(
    device,
    getGPURasterReprojectionParameterValues({
      sourceGrid: grid,
      destinationGrid: grid
    })
  );
  const values = createOutputBuffer(device, 6);
  const validity = createOutputBuffer(device, 6);
  const labels = createOutputBuffer(device, 6);
  const contributor = new GPURasterTileReprojection({
    sourceGrid: grid,
    destinationGrid: grid,
    method: 'nearest',
    parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', 20),
    sources: [
      {
        pixelBounds: [0, 0, 4, 1],
        input: {
          id: 'base',
          format,
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'base', base, format, 4)
          }
        } as GPURasterBand
      },
      {
        pixelBounds: [1, 0, 3, 1],
        input: {
          id: 'overlap',
          format,
          noDataValue: 9,
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'overlap', overlap, format, 2)
          },
          validity: importGraphBuffer(graph, 'mask', mask, 'uint32', 2)
        } as GPURasterBand
      },
      {
        pixelBounds: [3, 0, 5, 1],
        input: {
          id: 'texture',
          format,
          noDataValue: 9,
          storage: {
            kind: 'texture',
            view: graph.createTextureView(
              graph.importTexture(
                {
                  id: 'texture',
                  width: 2,
                  height: 1,
                  format: textureFormat,
                  usage: texture.props.usage
                },
                texture
              )
            )
          }
        } as GPURasterBand
      }
    ],
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 6),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 6),
      labels: importGraphBuffer(graph, 'labels', labels, format, 6)
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(contributor);
    compiled = graph.compile();
    const expectedLabels = [nativeLimit >>> 0, 7, 9, 0, 0x01000001, 0];
    const expectedValidity = [1, 0, 0, 0, 1, 0];
    submitGraph(device, compiled, undefined);
    expect(await readUint32(labels, 6)).toEqual(expectedLabels);
    expect(await readUint32(validity, 6)).toEqual(expectedValidity);
    parameters.write(
      getGPURasterReprojectionParameterValues({
        sourceGrid: grid,
        destinationGrid: {...grid, affine: [1, 0, 1, 0, 1, 0]}
      })
    );
    submitGraph(device, compiled, undefined);
    expect(await readUint32(labels, 6)).toEqual([...expectedLabels.slice(1), 0]);
    expect(await readUint32(validity, 6)).toEqual([...expectedValidity.slice(1), 0]);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    texture.destroy();
    for (const buffer of [base, overlap, mask, parameters, values, validity, labels])
      buffer.destroy();
  }
});

it.each([
  'source authority',
  'destination authority',
  'source wellKnownText',
  'destination wellKnownText',
  'source projectionJson',
  'destination projectionJson'
] as const)('final3 H3 tiled one-cell output survives mutation of %s', async mutation => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const run = async (mutate: boolean) => {
    const graph = new GPUCommandGraph(device);
    const makeGrid = () => ({
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0] as const,
      pixelInterpretation: 'point' as const,
      coordinateReferenceSystem: {
        authority: 'EPSG:4326',
        wellKnownText: 'GEOGCRS["WGS 84"]',
        projectionJson: {id: {authority: 'EPSG', code: 4326}, axis: [{name: 'latitude'}]}
      }
    });
    const source = makeGrid();
    const destination = makeGrid();
    const input = createInputBuffer(device, Float32Array.of(22));
    const values = createOutputBuffer(device, 1);
    const validity = createOutputBuffer(device, 1);
    const contributor = new GPURasterTileReprojection({
      sourceGrid: source,
      destinationGrid: destination,
      sources: [
        {
          pixelBounds: [0, 0, 1, 1],
          input: {
            id: 'one-cell',
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(graph, 'one-cell', input, 'float32', 1)
            }
          }
        }
      ],
      output: {
        values: importGraphBuffer(graph, 'values', values, 'float32', 1),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1)
      }
    });
    if (mutate) {
      const crs = (mutation.startsWith('source') ? source : destination).coordinateReferenceSystem;
      if (mutation.endsWith('authority')) crs.authority = 'EPSG:3857';
      if (mutation.endsWith('wellKnownText'))
        crs.wellKnownText = 'PROJCRS["WGS 84 / Pseudo-Mercator"]';
      if (mutation.endsWith('projectionJson')) {
        crs.projectionJson.id.code = 3857;
        crs.projectionJson.axis[0].name = 'easting';
      }
    }
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      return {values: await readFloat32(values, 1), validity: await readUint32(validity, 1)};
    } finally {
      compiled.destroy();
      contributor.destroy();
      input.destroy();
      values.destroy();
      validity.destroy();
    }
  };
  const control = await run(false);
  expect(control).toEqual({values: [22], validity: [1]});
  expect(await run(true)).toEqual(control);
});

it.each([
  'source dimensions',
  'destination dimensions',
  'source affine',
  'destination affine',
  'inherited fields'
] as const)('final2 G2/F4 tiled output retains the second source cell with %s', async mutation => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const run = async (mutate: boolean) => {
    const graph = new GPUCommandGraph(device);
    const source = {
      width: 2,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0] as [number, number, number, number, number, number],
      pixelInterpretation: 'point' as const
    };
    const destination = {...source, affine: [...source.affine] as typeof source.affine};
    const input = createInputBuffer(device, Float32Array.of(22));
    const values = createOutputBuffer(device, 2);
    const validity = createOutputBuffer(device, 2);
    const props: GPURasterTileReprojectionProps = {
      sourceGrid: source,
      destinationGrid: destination,
      sources: [
        {
          pixelBounds: [1, 0, 2, 1],
          input: {
            id: 'second-cell',
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(graph, 'second-cell', input, 'float32', 1)
            }
          }
        }
      ],
      method: 'nearest',
      output: {
        values: importGraphBuffer(graph, 'values', values, 'float32', 2),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 2)
      }
    };
    const inheritedProps =
      mutate && mutation === 'inherited fields'
        ? Object.create({
            ...props,
            sourceGrid: Object.create(source),
            destinationGrid: Object.create(destination),
            sources: props.sources.map(tile => Object.create(tile)),
            output: Object.create(props.output)
          })
        : props;
    const contributor = new GPURasterTileReprojection(inheritedProps);
    if (mutate) {
      if (mutation === 'source dimensions') source.width = 1;
      if (mutation === 'destination dimensions') destination.width = 1;
      if (mutation === 'source affine') source.affine[2] = 1;
      if (mutation === 'destination affine') destination.affine[2] = 1;
      if (mutation === 'inherited fields') source.width = 1;
    }
    graph.add(contributor);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      return {values: await readFloat32(values, 2), validity: await readUint32(validity, 2)};
    } finally {
      compiled.destroy();
      contributor.destroy();
      input.destroy();
      values.destroy();
      validity.destroy();
    }
  };
  const control = await run(false);
  const actual = await run(true);
  expect(control.validity).toEqual([0, 1]);
  expect(actual.validity).toEqual(control.validity);
  expect(Number.isNaN(control.values[0])).toBe(true);
  expect(Number.isNaN(actual.values[0])).toBe(true);
  expect(control.values[1]).toBe(22);
  expect(actual.values[1]).toBe(control.values[1]);
});

for (const scenario of ['seam', 'missing', 'overlap'] as const) {
  for (const noDataPolicy of ['propagate', 'renormalize'] as const) {
    it(`GPU source tile routing matches independent ${scenario}/${noDataPolicy} reference`, async () => {
      const testDevice = await getWebGPUTestDevice('core');
      requireTestDevice(testDevice);
      const device = testDevice;
      const graph = new GPUCommandGraph(device);
      const buffers: ReturnType<typeof createOutputBuffer>[] = [];
      function tile(
        values: number[],
        pixelBounds: GPURasterReprojectionSourceTile['pixelBounds']
      ): GPURasterReprojectionSourceTile {
        const buffer = createInputBuffer(device, Float32Array.from(values));
        buffers.push(buffer);
        return {
          pixelBounds,
          input: {
            id: `tile-${buffers.length}`,
            format: 'float32',
            noDataValue: -999,
            storage: {
              kind: 'buffer',
              values: importGraphBuffer(
                graph,
                `tile-${buffers.length}`,
                buffer,
                'float32',
                values.length
              )
            }
          }
        };
      }
      const sources = [tile([10, 20, 50, 60], [0, 0, 2, 2])];
      if (scenario !== 'missing') sources.push(tile([30, 40, 70, 80], [2, 0, 4, 2]));
      if (scenario === 'overlap') sources.push(tile([200, -999, 600, 700], [1, 0, 3, 2]));
      const values = createOutputBuffer(device, 8);
      const validity = createOutputBuffer(device, 8);
      buffers.push(values, validity);
      const contributor = new GPURasterTileReprojection({
        sourceGrid,
        sources,
        noDataPolicy,
        method: 'bilinear',
        destinationGrid: {...sourceGrid, affine: [1, 0, 0.5, 0, -1, 2]},
        output: {
          values: importGraphBuffer(graph, 'values', values, 'float32', 8),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 8)
        }
      });
      graph.add(contributor);
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled, undefined);
        const expected =
          scenario === 'seam'
            ? noDataPolicy === 'propagate'
              ? reference.seamStrict
              : reference.seamRenormalize
            : scenario === 'missing'
              ? noDataPolicy === 'propagate'
                ? reference.missingStrict
                : reference.missingRenormalize
              : noDataPolicy === 'propagate'
                ? reference.overlapStrict
                : reference.overlapRenormalize;
        const result = await readFloat32(values, 8);
        expect(await readUint32(validity, 8)).toEqual(
          expected.map(value => Number(value !== null))
        );
        expected.forEach((value, index) =>
          value === null
            ? expect(result[index]).toBeNaN()
            : expect(result[index]).toBeCloseTo(value, 5)
        );
        // Rerun the same compiled graph after changing borrowed GPU-resident source storage.
        buffers[0].write(Float32Array.from([110, 120, 150, 160]));
        submitGraph(device, compiled, undefined);
        const updated = await readFloat32(values, 8);
        expect(updated[0]).toBeCloseTo(scenario === 'overlap' ? 155 : 115, 5);
      } finally {
        compiled.destroy();
        contributor.destroy();
        buffers.forEach(buffer => buffer.destroy());
      }
    });
  }
}

it('an empty resident tile set produces explicit uncovered nodata', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const values = createOutputBuffer(device, 8);
  const validity = createOutputBuffer(device, 8);
  const contributor = new GPURasterTileReprojection({
    sourceGrid,
    destinationGrid: sourceGrid,
    sources: [],
    method: 'nearest',
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 8),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 8)
    }
  });
  graph.add(contributor);
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await readUint32(validity, 8)).toEqual(Array(8).fill(0));
    expect((await readFloat32(values, 8)).every(Number.isNaN)).toBe(true);
  } finally {
    compiled.destroy();
    contributor.destroy();
    values.destroy();
    validity.destroy();
  }
});

it('four resident tiles supply all bilinear taps across a corner seam', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  const sources = [
    {values: [10, 20], pixelBounds: [0, 0, 2, 1] as const},
    {values: [30, 40], pixelBounds: [2, 0, 4, 1] as const},
    {values: [50, 60], pixelBounds: [0, 1, 2, 2] as const},
    {values: [70, 80], pixelBounds: [2, 1, 4, 2] as const}
  ].map((tile, index) => {
    const buffer = createInputBuffer(device, Float32Array.from(tile.values));
    buffers.push(buffer);
    return {
      pixelBounds: tile.pixelBounds,
      input: {
        id: `tile-${index}`,
        format: 'float32' as const,
        storage: {
          kind: 'buffer' as const,
          values: importGraphBuffer(graph, `tile-${index}`, buffer, 'float32', 2)
        }
      }
    };
  });
  const values = createOutputBuffer(device, 3);
  const validity = createOutputBuffer(device, 3);
  buffers.push(values, validity);
  const contributor = new GPURasterTileReprojection({
    sourceGrid,
    sources,
    method: 'bilinear',
    destinationGrid: {...sourceGrid, width: 3, height: 1, affine: [1, 0, 0.5, 0, -1, 1.5]},
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 3),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 3)
    }
  });
  graph.add(contributor);
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(values, 3)).toEqual(reference.diagonalRasterio);
    expect(await readUint32(validity, 3)).toEqual([1, 1, 1]);
  } finally {
    compiled.destroy();
    contributor.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});

it('32 calibrated source tiles execute on a core device without tile binding arrays', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  const sources = Array.from({length: 32}, (_, index) => {
    const buffer = createInputBuffer(device, Uint32Array.of(index));
    buffers.push(buffer);
    return {
      pixelBounds: [index, 0, index + 1, 1] as const,
      input: {
        id: `tile-${index}`,
        format: 'uint32' as const,
        scale: 2,
        offset: 5,
        storage: {
          kind: 'buffer' as const,
          values: importGraphBuffer(graph, `tile-${index}`, buffer, 'uint32', 1)
        }
      }
    };
  });
  const grid = {...sourceGrid, width: 32, height: 1};
  const values = createOutputBuffer(device, 32);
  const validity = createOutputBuffer(device, 32);
  buffers.push(values, validity);
  const contributor = new GPURasterTileReprojection({
    sourceGrid: grid,
    destinationGrid: grid,
    sources,
    method: 'nearest',
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 32),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 32)
    }
  });
  graph.add(contributor);
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(values, 32)).toEqual(
      Array.from({length: 32}, (_, index) => index * 2 + 5)
    );
    expect(await readUint32(validity, 32)).toEqual(Array(32).fill(1));
  } finally {
    compiled.destroy();
    contributor.destroy();
    buffers.forEach(buffer => buffer.destroy());
  }
});
