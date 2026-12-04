// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionPlan, compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterReprojectionParameterValues,
  GPURasterReprojection
} from '../../src/raster-analysis/gpu-raster-reprojection';
import {
  GPURasterTileReprojection,
  type GPURasterReprojectionSourceTile
} from '../../src/raster-analysis/gpu-raster-tile-reprojection';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {sampleRasterOnCPU} from './raster-reprojection-window-oracle';

function expectSamples(
  actual: number[],
  validity: number[],
  expected: number[],
  tolerance: number
) {
  expect(validity).toEqual(expected.map(value => Number(Number.isFinite(value))));
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (!Number.isFinite(value)) expect(actual[index]).toBeNaN();
    else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(tolerance);
    }
  });
}

it.each([
  ['cubic', 'propagate'],
  ['cubic', 'renormalize'],
  ['lanczos-3', 'propagate'],
  ['lanczos-3', 'renormalize']
] as const)('%s with %s matches an independent 2D oracle including a masked cell and edges', async (method, noDataPolicy) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const sourceGrid = {
    width: 8,
    height: 7,
    affine: [1, 0, 0, 0, -1, 0] as const,
    pixelInterpretation: 'area' as const
  };
  const destinationGrid = {...sourceGrid, affine: [1, 0, 0.5, 0, -1, -0.5] as const};
  const count = 56;
  const sourceValues = Float32Array.from({length: count}, (_, index) => {
    const column = index % 8;
    const row = Math.floor(index / 8);
    return column ** 2 - 7 * row + (row === 4 && column === 2 ? 33 : column * row);
  });
  const sourceValidity = Uint32Array.from({length: count}, (_, index) =>
    Number(index !== 3 * 8 + 7)
  );
  const sourceBuffer = createInputBuffer(device, sourceValues);
  const maskBuffer = createInputBuffer(device, sourceValidity);
  const values = createOutputBuffer(device, count);
  const validity = createOutputBuffer(device, count);
  const contributor = new GPURasterReprojection({
    sourceGrid,
    destinationGrid,
    method,
    noDataPolicy,
    input: {
      id: 'input',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'source', sourceBuffer, 'float32', count)
      },
      validity: importGraphBuffer(graph, 'mask', maskBuffer, 'uint32', count)
    },
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', count),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', count)
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const lookup = (column: number, row: number) => {
      if (column < 0 || column >= 8 || row < 0 || row >= 7) return undefined;
      const index = row * 8 + column;
      return sourceValidity[index] ? sourceValues[index] : undefined;
    };
    const expected = Array.from({length: count}, (_, index) =>
      sampleRasterOnCPU(
        lookup,
        (index % 8) + 0.5,
        Math.floor(index / 8) + 0.5,
        method,
        noDataPolicy
      )
    );
    expect(expected.some(Number.isFinite)).toBe(true);
    graph.add(contributor);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), expected, 0.0002);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [sourceBuffer, maskBuffer, values, validity]) buffer.destroy();
  }
});

it('normalizes a negative-only tap and withholds a nearly cancelled Keys sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const sourceGrid: GPURasterMetadata = {
    width: 4,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const destinationGrid: GPURasterMetadata = {
    ...sourceGrid,
    width: 1,
    affine: [1, 0, 1.5, 0, 1, 0]
  };
  const sourceValues = createInputBuffer(device, Float32Array.of(8, 1, 4, 0));
  const mask = createInputBuffer(device, Uint32Array.of(1, 0, 0, 0));
  const parameters = createInputBuffer(
    device,
    getGPURasterReprojectionParameterValues({sourceGrid, destinationGrid})
  );
  const values = createOutputBuffer(device, 1);
  const validity = createOutputBuffer(device, 1);
  const contributor = new GPURasterReprojection({
    sourceGrid,
    destinationGrid,
    method: 'cubic',
    noDataPolicy: 'renormalize',
    parameters: importGraphBuffer(graph, 'affine', parameters, 'float32', 20),
    input: {
      id: 'input',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'input', sourceValues, 'float32', 4)
      },
      validity: importGraphBuffer(graph, 'mask', mask, 'uint32', 4)
    },
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 1),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1)
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(contributor);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const first = sampleRasterOnCPU(
      column => (column === 0 ? 8 : undefined),
      1.5,
      0,
      'cubic',
      'renormalize'
    );
    expect(first).toBe(8);
    expectSamples(await readFloat32(values), await readUint32(validity), [first], 0);

    const almostOne = 1 - 2 ** -22;
    mask.write(Uint32Array.of(1, 0, 1, 0));
    parameters.write(
      getGPURasterReprojectionParameterValues({
        sourceGrid,
        destinationGrid: {...destinationGrid, affine: [1, 0, almostOne, 0, 1, 0]}
      })
    );
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), [NaN], 0);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [sourceValues, mask, parameters, values, validity]) buffer.destroy();
  }
});

it.each([
  'cubic',
  'lanczos-3'
] as const)('%s preserves tiny taps and enforces its sample magnitude limit', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const sourceGrid: GPURasterMetadata = {
    width: 6,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const destinationGrid: GPURasterMetadata = {...sourceGrid, width: 1};
  const pack = (column: number) =>
    getGPURasterReprojectionParameterValues({
      sourceGrid,
      destinationGrid: {...destinationGrid, affine: [1, 0, column, 0, 1, 0]}
    });
  const source = createInputBuffer(device, new Float32Array(6).fill(8));
  const mask = createInputBuffer(device, new Uint32Array(6));
  const parameters = createInputBuffer(device, pack(0));
  const values = createOutputBuffer(device, 1);
  const validity = createOutputBuffer(device, 1);
  const contributor = new GPURasterReprojection({
    sourceGrid,
    destinationGrid,
    method,
    noDataPolicy: 'renormalize',
    parameters: importGraphBuffer(graph, 'affine', parameters, 'float32', 20),
    input: {
      id: 'input',
      format: 'float32',
      storage: {kind: 'buffer', values: importGraphBuffer(graph, 'source', source, 'float32', 6)},
      validity: importGraphBuffer(graph, 'mask', mask, 'uint32', 6)
    },
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 1),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1)
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(contributor);
    compiled = graph.compile();
    const tinyPhase = 2 ** -30;
    const outerTap = method === 'cubic' ? 2 : 3;
    for (const [column, tapColumn] of [
      [tinyPhase, 1],
      [tinyPhase, outerTap],
      [-tinyPhase, 1]
    ]) {
      const singleValidTap = new Uint32Array(6);
      singleValidTap[tapColumn] = 1;
      parameters.write(pack(column));
      mask.write(singleValidTap);
      submitGraph(device, compiled, undefined);
      expectSamples(await readFloat32(values), await readUint32(validity), [8], 2e-6);
    }

    parameters.write(pack(2.5));
    mask.write(new Uint32Array(6).fill(1));
    const maximumMagnitude = 2 ** 122;
    source.write(new Float32Array(6).fill(maximumMagnitude));
    submitGraph(device, compiled, undefined);
    expectSamples(
      await readFloat32(values),
      await readUint32(validity),
      [maximumMagnitude],
      maximumMagnitude * 1e-6
    );

    // At a cubic half cell the third partial sum would reach 17M/16 for M = 3.3e38.
    source.write(new Float32Array(6).fill(3.3e38));
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), [NaN], 0);

    // One tap cannot overflow its partial sum, but the documented magnitude limit still applies.
    parameters.write(pack(2));
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), [NaN], 0);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [source, mask, parameters, values, validity]) buffer.destroy();
  }
});

it.each([
  {
    name: 'nearest half-cell tie with a one-cell window',
    sourceValues: [4, 12],
    method: 'nearest',
    column: 0.5,
    capacity: 1,
    expected: 12,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'default bilinear exact fit',
    sourceValues: [4, 12],
    method: undefined,
    column: 0.5,
    capacity: 2,
    expected: 8,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'default bilinear overflow',
    sourceValues: [4, 12],
    method: undefined,
    column: 0.5,
    capacity: 1,
    expected: NaN,
    overflowWord: 1,
    mutate: false
  },
  {
    name: 'default bilinear exact center uses one cell',
    sourceValues: [4, 12],
    method: undefined,
    column: 0,
    capacity: 1,
    expected: 4,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'default bilinear just inside the source uses both contributing cells',
    sourceValues: [4, 12],
    method: undefined,
    column: 2 ** -26,
    capacity: 1,
    expected: NaN,
    overflowWord: 1,
    mutate: false
  },
  {
    name: 'default bilinear propagates a tiny outside tap',
    sourceValues: [4, 12],
    method: undefined,
    column: -(2 ** -26),
    capacity: 1,
    expected: NaN,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'default bilinear renormalizes a tiny outside tap',
    sourceValues: [4, 12],
    method: undefined,
    column: -(2 ** -26),
    capacity: 1,
    noDataPolicy: 'renormalize',
    expected: 4,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'cubic integer center without a halo',
    sourceValues: [4, 12],
    method: 'cubic',
    column: 1,
    capacity: 1,
    expected: 12,
    overflowWord: 0,
    mutate: false
  },
  {
    name: 'validated metadata after public band edits',
    sourceValues: [7],
    method: undefined,
    column: 0,
    capacity: 1,
    expected: 7,
    overflowWord: 0,
    mutate: true
  }
] as const)('selects support for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const {sourceValues, method, column, capacity, expected, overflowWord, mutate} = fixture;
  const width = sourceValues.length;
  const sourceGrid: GPURasterMetadata = {
    width,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const source = createInputBuffer(device, Float32Array.from(sourceValues));
  const values = createOutputBuffer(device, 1);
  const validity = createOutputBuffer(device, 1);
  const overflow = createOutputBuffer(device, 1);
  const contributor = new GPURasterTileReprojection({
    sourceGrid,
    destinationGrid: {...sourceGrid, width: 1, affine: [1, 0, column, 0, 1, 0]},
    ...(method ? {method} : {}),
    noDataPolicy: 'noDataPolicy' in fixture ? fixture.noDataPolicy : undefined,
    maximumSourceWindowCellCount: capacity,
    sources: [
      {
        pixelBounds: [0, 0, width, 1],
        input: {
          id: 'input',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'source', source, 'float32', width)
          }
        }
      }
    ],
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 1),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1),
      status: {candidateOverflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1)}
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    if (mutate) {
      const publicBand = contributor.props.sources[0].input;
      publicBand.scale = 2;
      publicBand.validity = contributor.props.output.validity;
    }
    graph.add(contributor);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), [expected], 0);
    if (Number.isFinite(expected)) {
      const expectedWord = new Uint32Array(Float32Array.of(expected).buffer)[0];
      expect(await readUint32(values)).toEqual([expectedWord]);
    }
    expect(await readUint32(overflow)).toEqual([overflowWord]);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [source, values, validity, overflow]) buffer.destroy();
  }
});

it('bounds an interior projected extremum, preserves tile priority, and rewrites overflow on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  // This is a logical lattice. Only two 5×9 tiles and one overlapping cell are resident.
  const sourceGrid: GPURasterMetadata = {
    width: 16384,
    height: 16384,
    affine: [1, 0, 500000, 0, -1, 4600000],
    pixelInterpretation: 'point'
  };
  const destinationGrid: GPURasterMetadata = {
    width: 3,
    height: 1,
    affine: [1, 0, -1, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const plan = compileProjectionPlan({
    bounds: [-2, -4, 2, 4],
    degree: 2,
    maxDepth: 0,
    tolerance: 1e-4,
    precision: 'double-single',
    projection: ([column, row]) => [102.25 + column, -(206.25 + row - 2 * column ** 2)]
  });
  const inverseProjection = compileProjectionProgram({
    precision: 'double-single',
    operations: [
      {type: 'adaptive', plan},
      {type: 'affine', scale: [1, 1], offset: [500000, 4600000]}
    ]
  });
  const pack = (affine: GPURasterMetadata['affine']) =>
    getGPURasterReprojectionParameterValues({
      sourceGrid,
      destinationGrid: {...destinationGrid, affine},
      inverseProjection
    });
  const parameters = createInputBuffer(device, pack(destinationGrid.affine));
  const values = createOutputBuffer(device, 3);
  const validity = createOutputBuffer(device, 3);
  const overflow = createOutputBuffer(device, 1);
  const overlayMask = createInputBuffer(device, Uint32Array.of(0));
  const overlayValues = createInputBuffer(device, Float32Array.of(500));
  const sourceValue = (column: number, row: number) =>
    (column - 102) ** 2 + 11 * (row - 204) + (column - 102) * (row - 204);
  const tileBuffers = [98, 103].map(left =>
    createInputBuffer(
      device,
      Float32Array.from({length: 45}, (_, index) =>
        sourceValue(left + (index % 5), 201 + Math.floor(index / 5))
      )
    )
  );
  const sources: GPURasterReprojectionSourceTile[] = tileBuffers.map((buffer, index) => ({
    pixelBounds: [98 + 5 * index, 201, 103 + 5 * index, 210],
    input: {
      id: `tile-${index}`,
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, `tile-${index}`, buffer, 'float32', 45)
      }
    }
  }));
  sources.push({
    pixelBounds: [104, 208, 105, 209],
    input: {
      id: 'overlay',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'overlay', overlayValues, 'float32', 1)
      },
      validity: importGraphBuffer(graph, 'overlay-mask', overlayMask, 'uint32', 1)
    }
  });
  const contributor = new GPURasterTileReprojection({
    sources,
    sourceGrid,
    destinationGrid,
    inverseProjection,
    method: 'lanczos-3',
    maximumSourceWindowCellCount: 64,
    parameters: importGraphBuffer(graph, 'affine', parameters, 'float32', 20),
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 3),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 3),
      status: {candidateOverflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1)}
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(contributor);
    compiled = graph.compile();
    const expected = (withOverlay: boolean) =>
      [-1, 0, 1].map(column =>
        sampleRasterOnCPU(
          (sourceColumn, sourceRow) => {
            if (sourceColumn === 104 && sourceRow === 208) return withOverlay ? 500 : undefined;
            if (sourceColumn < 98 || sourceColumn >= 108 || sourceRow < 201 || sourceRow >= 210)
              return undefined;
            return sourceValue(sourceColumn, sourceRow);
          },
          102.25 + column,
          206.25 - 2 * column ** 2,
          'lanczos-3',
          'propagate'
        )
      );
    // Columns 99–106 and rows 202–209 yield an 8×8 window. The middle sample alone needs row 208.
    expect(expected(false).map(Number.isFinite)).toEqual([true, false, true]);
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), expected(false), 0.0005);
    expect(await readUint32(overflow)).toEqual([0]);

    overlayMask.write(Uint32Array.of(1));
    submitGraph(device, compiled, undefined);
    expectSamples(await readFloat32(values), await readUint32(validity), expected(true), 0.0005);
    expect(await readUint32(overflow)).toEqual([0]);

    // The shear shifts the first row footprint upwards by two cells, requiring 8×10 scratch.
    parameters.write(pack([1, 0, -1, 2, 1, -2]));
    submitGraph(device, compiled, undefined);
    expect(await readUint32(overflow)).toEqual([1]);
    expectSamples(await readFloat32(values), await readUint32(validity), [NaN, NaN, NaN], 0);

    // Every centre is outside the inverse projection domain. Empty support clears overflow.
    parameters.write(pack([1, 0, -1, 0, 1, 6]));
    submitGraph(device, compiled, undefined);
    expect(await readUint32(overflow)).toEqual([0]);
    expectSamples(await readFloat32(values), await readUint32(validity), [NaN, NaN, NaN], 0);

    parameters.write(pack(destinationGrid.affine));
    submitGraph(device, compiled, undefined);
    expect(await readUint32(overflow)).toEqual([0]);
    expectSamples(await readFloat32(values), await readUint32(validity), expected(true), 0.0005);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [
      ...tileBuffers,
      overlayMask,
      overlayValues,
      values,
      validity,
      overflow,
      parameters
    ])
      buffer.destroy();
  }
});

it('uses the cropped integer mosaic for exact nearest labels and half-cell ties', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const sourceGrid: GPURasterMetadata = {
    width: 1024,
    height: 1024,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const input = createInputBuffer(device, Uint32Array.of(1, 0x01000001, 0xffffffff));
  const values = createOutputBuffer(device, 2);
  const validity = createOutputBuffer(device, 2);
  const labels = createOutputBuffer(device, 2);
  const overflow = createOutputBuffer(device, 1);
  const contributor = new GPURasterTileReprojection({
    sourceGrid,
    destinationGrid: {...sourceGrid, width: 2, height: 1, affine: [1, 0, 100.5, 0, 1, 300]},
    method: 'nearest',
    maximumSourceWindowCellCount: 2,
    sources: [
      {
        pixelBounds: [100, 300, 103, 301],
        input: {
          id: 'labels',
          format: 'uint32',
          storage: {kind: 'buffer', values: importGraphBuffer(graph, 'input', input, 'uint32', 3)}
        }
      }
    ],
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32', 2),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 2),
      labels: importGraphBuffer(graph, 'labels', labels, 'uint32', 2),
      status: {candidateOverflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1)}
    }
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(contributor);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(labels)).toEqual([0x01000001, 0xffffffff]);
    expect(await readFloat32(values)).toEqual([16777216, 4294967296]);
    expect(await readUint32(validity)).toEqual([1, 1]);
    expect(await readUint32(overflow)).toEqual([0]);
  } finally {
    compiled?.destroy();
    contributor.destroy();
    for (const buffer of [input, values, validity, labels, overflow]) buffer.destroy();
  }
});
