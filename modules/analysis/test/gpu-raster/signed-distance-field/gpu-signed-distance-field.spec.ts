// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {RasterGridAffine} from '../../../src/analysis-core/contracts/raster-grid';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT,
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT,
  getGPUSignedDistanceFieldParameterValues,
  GPUSignedDistanceField,
  GPUSignedDistanceFieldOperation,
  type GPUSignedDistanceFieldSettings
} from '../../../src/raster-analysis/signed-distance-field';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  AFFINE_CANCELLATION_GRID,
  AFFINE_CANCELLATION_RINGS,
  LONG_EDGE_GRID,
  LONG_EDGE_RINGS,
  MULTIPOLYGON_GRID,
  MULTIPOLYGON_RINGS,
  NEAR_DIAGONAL_GRID,
  NEAR_DIAGONAL_RINGS,
  NONZERO_CANCELLATION_GRID,
  computeSignedDistanceOracle,
  packRings
} from './signed-distance-field-oracle';

type Frame = {distances: number[]; validity: number[]; complete: number};
type Rings = Parameters<typeof packRings>[0];
type FrameBuffers = {
  parameters: Float32Array;
  positions: Float32Array;
  ringOffsets: Uint32Array;
};

async function withSignedDistanceField(
  grid: RasterGridAffine,
  rings: Rings,
  settings: GPUSignedDistanceFieldSettings,
  check: (submit: (updates?: Partial<FrameBuffers>) => Promise<Frame>) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const data = packRings(rings);
  const cellCount = grid.width * grid.height;
  const parameterBuffer = createInputBuffer(
    device,
    getGPUSignedDistanceFieldParameterValues(settings, grid)
  );
  const offsetBuffer = createInputBuffer(device, data.ringOffsets);
  // First row is deliberately outside the view. This exercises the packed position offset.
  const paddedPositions = new Float32Array(data.positions.length + 2);
  paddedPositions.fill(NaN, 0, 2);
  paddedPositions.set(data.positions, 2);
  const positionBuffer = createInputBuffer(device, paddedPositions);
  const distances = createOutputBuffer(device, cellCount);
  const validity = createOutputBuffer(device, cellCount);
  const complete = createOutputBuffer(device, 1);
  let compiled: CompiledGPUCommandGraph | undefined;

  try {
    const positionHandle = graph.importBuffer(
      {id: 'positions', byteLength: positionBuffer.byteLength, usage: positionBuffer.usage},
      positionBuffer
    );
    graph.add(
      new GPUSignedDistanceField({
        grid,
        localOrigin: settings.localOrigin,
        positions: graph.createDataView(positionHandle, {
          format: 'float32x2',
          length: data.positions.length / 2,
          byteOffset: 8
        }),
        ringOffsets: importGraphBuffer(graph, 'ring-offsets', offsetBuffer, 'uint32'),
        parameters: importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32'),
        output: {
          distances: importGraphBuffer(graph, 'distances', distances, 'float32'),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          status: {complete: importGraphBuffer(graph, 'complete', complete, 'uint32')}
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    await check(async (updates = {}) => {
      if (updates.parameters) parameterBuffer.write(updates.parameters);
      if (updates.positions) positionBuffer.write(updates.positions, 8);
      if (updates.ringOffsets) offsetBuffer.write(updates.ringOffsets);
      submitGraph(device, compiledGraph);
      const [resultDistances, resultValidity, resultStatus] = await Promise.all([
        readFloat32(distances),
        readUint32(validity),
        readUint32(complete)
      ]);
      return {distances: resultDistances, validity: resultValidity, complete: resultStatus[0]};
    });
  } finally {
    compiled?.destroy();
    for (const buffer of [
      parameterBuffer,
      offsetBuffer,
      positionBuffer,
      distances,
      validity,
      complete
    ]) {
      buffer.destroy();
    }
  }
}

function expectCompleteField(actual: Frame, expected: number[]): void {
  expect(actual.complete).toBe(1);
  expect(actual.distances).toHaveLength(expected.length);
  expect(actual.validity).toEqual(expected.map(value => (Number.isFinite(value) ? 1 : 0)));
  for (const [index, distance] of expected.entries()) {
    if (Number.isNaN(distance)) {
      expect(actual.distances[index], `cell ${index}`).toBeNaN();
    } else if (distance === 0) {
      expect(actual.distances[index], `cell ${index}`).toBe(0);
    } else {
      // Allow f32 distance arithmetic and grid-affine evaluation, while still asserting sign.
      expect(Number.isFinite(actual.distances[index]), `cell ${index}`).toBe(true);
      expect(Math.sign(actual.distances[index]), `cell ${index}`).toBe(Math.sign(distance));
      expect(Math.abs(actual.distances[index] - distance), `cell ${index}`).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(distance))
      );
    }
  }
}

it('matches the CPU on off-center edges, a same-winding hole and disjoint polygon parts', async () => {
  const grid = MULTIPOLYGON_GRID;
  const rings = MULTIPOLYGON_RINGS;
  await withSignedDistanceField(grid, rings, {}, async submit => {
    expectCompleteField(await submit(), computeSignedDistanceOracle(grid, rings));
    // A narrow band must still classify cells when the crossing edges are outside the band.
    const maximumDistance = 0.125;
    const parameters = getGPUSignedDistanceFieldParameterValues({maximumDistance}, grid);
    expectCompleteField(
      await submit({parameters}),
      computeSignedDistanceOracle(grid, rings, maximumDistance)
    );

    const invalidOffsets = Uint32Array.of(0, 8, 4, 11);
    const badPositions = packRings(rings).positions;
    badPositions[0] = NaN;
    const badParameters = parameters.slice();
    badParameters[7] = -2;
    for (const updates of [
      {ringOffsets: invalidOffsets},
      {ringOffsets: packRings(rings).ringOffsets, positions: badPositions},
      {positions: packRings(rings).positions, parameters: badParameters}
    ]) {
      const invalid = await submit(updates);
      expect(invalid.complete).toBe(0);
      expect(invalid.distances.every(Number.isNaN)).toBe(true);
      expect(invalid.validity).toEqual(Array(grid.width * grid.height).fill(0));
    }
    expectCompleteField(
      await submit({parameters}),
      computeSignedDistanceOracle(grid, rings, maximumDistance)
    );
  });
});

it('returns positive zero at vertices and along a diagonal with repeated closure', async () => {
  const grid: RasterGridAffine = {
    width: 4,
    height: 4,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const rings = [
    [
      [0.5, 0.5],
      [2.5, 0.5],
      [0.5, 2.5],
      [0.5, 0.5]
    ]
  ] as const;
  await withSignedDistanceField(grid, rings, {}, async submit => {
    const field = await submit();
    expectCompleteField(field, computeSignedDistanceOracle(grid, rings));
    expect(field.distances[0]).toBe(0);
    expect(field.distances[5]).toBe(0);
    expect(field.distances[7]).toBeCloseTo(Math.SQRT2, 6);
  });
});

it('indexes edges that never touch a sheared point raster with a large world origin', async () => {
  const localOrigin = [4_000_000, 6_000_000] as const;
  const grid: RasterGridAffine = {
    width: 3,
    height: 2,
    affine: [1, 0.5, localOrigin[0], 0, -1, localOrigin[1]],
    pixelInterpretation: 'point'
  };
  const rings = [
    [
      [-1.5, -2.5],
      [4.25, -2.5],
      [4.25, 2],
      [-1.5, 2]
    ]
  ] as const;
  await withSignedDistanceField(grid, rings, {localOrigin}, async submit => {
    expectCompleteField(
      await submit(),
      computeSignedDistanceOracle(grid, rings, Infinity, localOrigin)
    );
  });
});

it('queries the level-by-level BVH with a non-power-of-two edge count', async () => {
  const rings = Array.from({length: 33}, (_, index) => {
    const left = index * 2 + 0.25;
    return [
      [left, 0.25],
      [left + 0.75, 0.25],
      [left + 0.75, 1.25],
      [left, 1.25]
    ] as const;
  });
  const grid: RasterGridAffine = {
    width: 66,
    height: 3,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  await withSignedDistanceField(grid, rings, {}, async submit => {
    expectCompleteField(await submit(), computeSignedDistanceOracle(grid, rings));
  });
});

it('publishes a complete no-data field when the geometry is empty', async () => {
  await withSignedDistanceField(MULTIPOLYGON_GRID, [], {}, async submit => {
    expectCompleteField(await submit(), computeSignedDistanceOracle(MULTIPOLYGON_GRID, []));
  });
});

it('keeps nearly collinear samples off the boundary through the mixed graph operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = NEAR_DIAGONAL_GRID;
  const {positions, ringOffsets} = packRings(NEAR_DIAGONAL_RINGS);
  const operation = new GPUSignedDistanceFieldOperation({
    grid,
    parameters: 'parameters',
    positions: 'positions',
    ringOffsets: 'ringOffsets',
    output: {distances: 'distances', validity: 'validity', status: {complete: 'complete'}}
  });
  try {
    const result = await runOperationGraph(device, {
      inputs: {
        parameters: {format: 'float32', values: getGPUSignedDistanceFieldParameterValues({}, grid)},
        positions: {format: 'float32x2', values: positions},
        ringOffsets: {format: 'uint32', values: ringOffsets}
      },
      operations: [operation],
      outputs: ['distances', 'validity', 'complete']
    });
    expectCompleteField(
      {
        distances: Array.from(result['distances']),
        validity: Array.from(result['validity']),
        complete: result['complete'][0]
      },
      computeSignedDistanceOracle(grid, NEAR_DIAGONAL_RINGS)
    );
  } finally {
    operation.destroy();
  }
});

it('recovers a nonzero cancelled determinant in both ring orientations', async () => {
  const ring = NEAR_DIAGONAL_RINGS[0];
  await withSignedDistanceField(NONZERO_CANCELLATION_GRID, [ring], {}, async submit => {
    const expected = 3 / Math.hypot(8192, 8193);
    for (const winding of [ring, [...ring].reverse()]) {
      const field = await submit({positions: packRings([winding]).positions});
      expectCompleteField(field, [expected]);
      expect(Math.abs(field.distances[0] - expected)).toBeLessThanOrEqual(2e-6 * expected);
    }
  });
});

it('keeps the unit term after cancellation between large affine terms', async () => {
  await withSignedDistanceField(
    AFFINE_CANCELLATION_GRID,
    AFFINE_CANCELLATION_RINGS,
    {},
    async submit => {
      const field = await submit();
      expect(field.distances[3]).toBe(-0.5); // Cell (1, 1) is exactly at (1, 1).
      expectCompleteField(
        field,
        computeSignedDistanceOracle(AFFINE_CANCELLATION_GRID, AFFINE_CANCELLATION_RINGS)
      );
    }
  );
});

function expectInvalidFrame(field: Frame, cellCount: number): void {
  expect(field.complete).toBe(0);
  expect(field.validity).toEqual(Array(cellCount).fill(0));
  expect(field.distances).toHaveLength(cellCount);
  expect(field.distances.every(Number.isNaN)).toBe(true);
}

it('checks the actual axes for invertibility on every replay', async () => {
  const grid = MULTIPOLYGON_GRID;
  const rings = MULTIPOLYGON_RINGS;
  await withSignedDistanceField(grid, rings, {}, async submit => {
    const expected = computeSignedDistanceOracle(grid, rings);
    expectCompleteField(await submit(), expected);
    for (const parameters of [
      Float32Array.of(0, 0, 0, 0, 0, 0, 1, Infinity),
      Float32Array.of(0, 0, 1, 1.5, 1.5, 2.25, 1, Infinity)
    ]) {
      expectInvalidFrame(await submit({parameters}), expected.length);
    }
    const parameters = getGPUSignedDistanceFieldParameterValues({}, grid);
    parameters[6] = 0;
    expectCompleteField(await submit({parameters}), expected);
  });
});

it('samples the maximum-width raster west of 16,384 disjoint rings', async () => {
  const width = GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT;
  const ringCount = GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT / 4;
  const rings = Array.from({length: ringCount}, (_, index) => {
    // Each pair of perimeter edges contains a crossing. The nearest ring is last.
    const west = width + 2 * (ringCount - 1 - index);
    return [
      [west, -1],
      [west + 1, -1],
      [west + 1, 1],
      [west, 1]
    ] as const;
  });
  const grid: RasterGridAffine = {
    width,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  // The narrow band isolates parity at both size caps. It still exercises the nearest edge
  // on the last sample. A per-edge parity walk would visit over 549 billion nodes.
  await withSignedDistanceField(grid, rings, {maximumDistance: 2}, async submit => {
    const field = await submit();
    expect(field.complete).toBe(1);
    expect(field.validity).toHaveLength(width);
    expect(field.validity.every(value => value === 1)).toBe(true);
    expect(field.distances).toHaveLength(width);
    expect(
      field.distances.every((value, column) => Math.abs(value - Math.min(2, width - column)) < 2e-6)
    ).toBe(true);
  });
}, 60_000);

it('reduces a subtree containing partial edges from two different rings', async () => {
  const grid: RasterGridAffine = {
    width: 1,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const rings = [
    [
      [2, -1],
      [-2, -1],
      [-2, 1],
      [2, 1],
      [2, 0.5]
    ],
    [
      [4, 1],
      [5, 1],
      [5, -1],
      [4, -1]
    ]
  ] as const;
  // Edges 4–7 are wholly right of the sample and have one crossing from each ring.
  await withSignedDistanceField(grid, rings, {}, async submit => {
    expectCompleteField(await submit(), [-1]);
  });
});

it('publishes positive zero on a long horizontal edge in both ring orientations', async () => {
  const ring = LONG_EDGE_RINGS[0];
  await withSignedDistanceField(LONG_EDGE_GRID, [ring], {}, async submit => {
    for (const winding of [ring, [...ring].reverse()]) {
      expectCompleteField(await submit({positions: packRings([winding]).positions}), [0]);
    }
  });
});

it('rejects a raw subnormal band and preserves signs with the smallest normal band', async () => {
  const grid = MULTIPOLYGON_GRID;
  const rings = MULTIPOLYGON_RINGS;
  await withSignedDistanceField(grid, rings, {}, async submit => {
    const expected = computeSignedDistanceOracle(grid, rings);
    expectCompleteField(await submit(), expected);
    const parameters = getGPUSignedDistanceFieldParameterValues({maximumDistance: 0}, grid);
    parameters[7] = 2 ** -140;
    expectInvalidFrame(await submit({parameters}), expected.length);
    parameters[7] = 0;
    expectCompleteField(await submit({parameters}), Array(expected.length).fill(0));
    parameters[7] = 2 ** -126;
    const normalBand = await submit({parameters});
    const clamped = computeSignedDistanceOracle(grid, rings, parameters[7]);
    expectCompleteField(normalBand, clamped);
    expect(normalBand.distances).toEqual(clamped);
  });
});
