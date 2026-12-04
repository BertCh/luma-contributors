// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {GPUPointCloudNeighborhoods} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods';
import {
  createPointCloudGridIndex,
  type PointCloudGrid
} from '../../src/pointcloud-analysis/operations/pointcloud-grid-index';
import {getGPUPointCloudGridParameterValues} from '../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {getPointCloudKernelNodes} from '../../src/pointcloud-analysis/operations/pointcloud-kernel-nodes';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  ENDPOINT_GRID_CASES,
  ENDPOINT_NEIGHBOR_CAPACITY,
  ENDPOINT_QUERY_ROWS,
  ENDPOINT_RADIUS,
  ICP_CANCELLATION_CASE,
  LOWER_FACE_POSITIONS,
  MAXIMUM_FINITE_FLOAT32,
  ORDINARY_ROUNDING_GRID,
  THREE_CELL_ENDPOINT_GRID,
  THREE_CELL_ENDPOINT_POSITIONS,
  getEndpointCorrespondencePoints,
  getEndpointPositions,
  getExhaustiveEndpointCorrespondence,
  getExhaustiveEndpointNeighborhoods,
  getReferenceGridIndex
} from './pointcloud-grid-endpoint-reference';

const LOWER_FACE_GRID = ENDPOINT_GRID_CASES[0].grid;
const EXPANDED_LOWER_FACE_GRID = {
  ...LOWER_FACE_GRID,
  origin: [-MAXIMUM_FINITE_FLOAT32, -(2 ** -29), 0]
} as const;
const LOWER_FACE_QUERIES = Uint32Array.of(0, 1, 2);
const LOWER_FACE_EXCLUDED = {
  indices: [0xffffffff, 0xffffffff, 2, 0xffffffff, 1, 0xffffffff],
  squaredDistanceWords: [0x7f7fffff, 0x7f7fffff, 0, 0x7f7fffff, 0, 0x7f7fffff],
  counts: [0, 1, 1],
  status: [1, 0, 0]
};

const NEIGHBORHOOD_CASES = [
  ...ENDPOINT_GRID_CASES.map(({name, endpoint, grid}) => ({
    name,
    positions: getEndpointPositions(endpoint),
    queryRows: ENDPOINT_QUERY_ROWS,
    frames: [{grid}]
  })),
  {
    name: 'the three-cell overflow midpoint',
    positions: THREE_CELL_ENDPOINT_POSITIONS,
    queryRows: Uint32Array.of(0, 1),
    frames: [{grid: THREE_CELL_ENDPOINT_GRID}]
  },
  {
    name: 'a static lower face above a query whose cell offset underflows',
    positions: LOWER_FACE_POSITIONS,
    queryRows: LOWER_FACE_QUERIES,
    frames: [{grid: LOWER_FACE_GRID, expectedIndexed: LOWER_FACE_EXCLUDED}]
  },
  {
    name: 'a runtime lower face moved across a fixed query and back',
    positions: LOWER_FACE_POSITIONS,
    queryRows: LOWER_FACE_QUERIES,
    frames: [
      {grid: EXPANDED_LOWER_FACE_GRID},
      {grid: LOWER_FACE_GRID, expectedIndexed: LOWER_FACE_EXCLUDED},
      {grid: EXPANDED_LOWER_FACE_GRID}
    ]
  }
] as const;

it.each(NEIGHBORHOOD_CASES)('publishes neighbors at $name', async testCase => {
  const {positions: values, queryRows: queries, frames} = testCase;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid} = frames[0];
    const positions = fixture.view('float32x3', values);
    const queryRows = fixture.view('uint32', queries);
    const gridParameters =
      frames.length > 1
        ? fixture.view('float32', getGPUPointCloudGridParameterValues(grid))
        : undefined;
    // The fallback grid would exclude the positive endpoint on the first runtime frame.
    const staticGrid = gridParameters ? {...grid, cellSize: 1} : grid;
    const outputs = (['exhaustive', 'serial', 'cooperative', 'cooperative-wide'] as const).map(
      route => {
        const queryCount = queries.length;
        const slotCount = queryCount * ENDPOINT_NEIGHBOR_CAPACITY;
        const indices = fixture.view('uint32', new Uint32Array(slotCount));
        const distances = fixture.view('float32', new Float32Array(slotCount));
        const counts = fixture.view('uint32', new Uint32Array(queryCount));
        const status = fixture.view('uint32', new Uint32Array(queryCount));
        fixture.graph.add(
          new GPUPointCloudNeighborhoods({
            id: route,
            positions: positions.view,
            queryRows: queryRows.view,
            radius: ENDPOINT_RADIUS,
            capacity: ENDPOINT_NEIGHBOR_CAPACITY,
            ...(route === 'exhaustive'
              ? {}
              : {strategy: route, grid: staticGrid, gridParameters: gridParameters?.view}),
            output: {
              indices: indices.view,
              squaredDistances: distances.view,
              counts: counts.view,
              status: status.view
            }
          })
        );
        return {
          route,
          readOutput: async () => ({
            indices: await readIntegers(indices.buffer),
            squaredDistanceWords: await readIntegers(distances.buffer),
            counts: await readIntegers(counts.buffer),
            status: await readIntegers(status.buffer)
          })
        };
      }
    );
    const exhaustive = getExhaustiveEndpointNeighborhoods(values, queries);
    for (const frame of frames) {
      gridParameters?.buffer.write(getGPUPointCloudGridParameterValues(frame.grid));
      await fixture.run();
      for (const {route, readOutput} of outputs) {
        const expected =
          route !== 'exhaustive' && 'expectedIndexed' in frame ? frame.expectedIndexed : exhaustive;
        expect(await readOutput()).toEqual(expected);
      }
    }
  } finally {
    fixture.destroy();
  }
});

const ICP_CASES = [
  ...ENDPOINT_GRID_CASES.map(({name, endpoint, grid}) => ({
    name,
    grid,
    ...getEndpointCorrespondencePoints(endpoint)
  })),
  {
    name: 'the three-cell overflow midpoint',
    grid: THREE_CELL_ENDPOINT_GRID,
    source: THREE_CELL_ENDPOINT_POSITIONS,
    target: THREE_CELL_ENDPOINT_POSITIONS
  },
  ICP_CANCELLATION_CASE
];

it.each(ICP_CASES)('matches exhaustive ICP at $name', async testCase => {
  const {grid, source: sourceValues, target: targetValues} = testCase;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = fixture.view('float32x3', sourceValues);
    const target = fixture.view('float32x3', targetValues);
    const outputs = [false, true].map(indexed => {
      const transform = fixture.view('float32', new Float32Array(16));
      const history = fixture.view('float32x3', new Float32Array(3));
      const inlierMask = fixture.view('uint32', new Uint32Array(source.view.length));
      const status = fixture.view('uint32', new Uint32Array(1));
      fixture.graph.add(
        new GPUPointCloudICP({
          id: indexed ? 'indexed-icp' : 'exhaustive-icp',
          source: source.view,
          target: target.view,
          maximumDistance: ENDPOINT_RADIUS,
          maximumIterations: 1,
          ...(indexed ? {targetGrid: grid} : {}),
          output: {
            transform: transform.view,
            history: history.view,
            inlierMask: inlierMask.view,
            status: status.view
          }
        })
      );
      return async () => ({
        transform: await readFloats(transform.buffer),
        history: await readFloats(history.buffer),
        mask: await readIntegers(inlierMask.buffer),
        status: await readIntegers(status.buffer)
      });
    });
    await fixture.run();
    const [exhaustive, indexed] = await Promise.all(outputs.map(readOutput => readOutput()));
    const expected = getExhaustiveEndpointCorrespondence(sourceValues, targetValues);
    // Fewer than three inliers expose correspondence while preserving the initial pose.
    expect(indexed).toEqual(exhaustive);
    expect(indexed.mask).toEqual(expected.mask);
    expect(indexed.history[0]).toBe(expected.count);
    expect(indexed.history[1]).toBeCloseTo(expected.residual, 6);
    expect(indexed.history[2]).toBe(0);
    expect(indexed.status).toEqual([GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES]);
    expect(indexed.transform).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

function addGridReadback(
  fixture: ReturnType<typeof makeSpatialFixture>,
  values: Float32Array,
  grid: PointCloudGrid,
  mode: '3d' | 'north' | 'south',
  includeFullFiniteRange = true
) {
  const positions = fixture.view('float32x3', values);
  const id = includeFullFiniteRange ? 'full-range-grid' : 'rounded-grid';
  const built = createPointCloudGridIndex(
    fixture.graph,
    id,
    positions.view,
    grid,
    mode !== '3d',
    mode === 'south' ? 'south' : 'north',
    undefined,
    includeFullFiniteRange
  );
  for (const node of built.nodes) fixture.graph.add(node);
  const indices = fixture.view('uint32', new Uint32Array(built.sortedIndices.length));
  const keys = fixture.view('uint32', new Uint32Array(built.sortedKeys.length));
  const offsets = fixture.view('uint32', new Uint32Array(built.offsets.length));
  for (const node of getPointCloudKernelNodes(fixture.graph, {
    id: `${id}-readback`,
    length: Math.max(indices.view.length, offsets.view.length),
    inputs: {
      sortedIndices: built.sortedIndices,
      sortedKeys: built.sortedKeys,
      gridOffsets: built.offsets
    },
    outputs: {indices: indices.view, keys: keys.view, offsets: offsets.view},
    body: `
if (index < ${indices.view.length}u) {
  writeIndices(index, readSortedIndices(index));
  writeKeys(index, readSortedKeys(index));
}
if (index < ${offsets.view.length}u) { writeOffsets(index, readGridOffsets(index)); }`
  })) {
    fixture.graph.add(node);
  }
  return async () => ({
    indices: await readIntegers(indices.buffer),
    keys: await readIntegers(keys.buffer),
    offsets: await readIntegers(offsets.buffer)
  });
}

it.each([
  '3d',
  'north',
  'south',
  'endpoint',
  'endpoint-upper-face'
] as const)('preserves half-open keys and stable source order in %s mode', async testMode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const endpoint = MAXIMUM_FINITE_FLOAT32;
    const mode = testMode === 'north' || testMode === 'south' ? testMode : '3d';
    const endpointGrid = testMode === 'endpoint' || testMode === 'endpoint-upper-face';
    const grid: PointCloudGrid = endpointGrid
      ? {
          origin: [-endpoint, endpoint, 0],
          cellSize: testMode === 'endpoint' ? 2 ** 127 : endpoint,
          dimensions: [testMode === 'endpoint' ? 6 : 2, 1, 1]
        }
      : {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 2, mode === '3d' ? 2 : 1]};
    const rows = endpointGrid
      ? [
          [endpoint, endpoint, 0],
          [-endpoint, -endpoint, 0],
          [-endpoint, endpoint, 0],
          [0, endpoint, 0],
          [endpoint, endpoint, 0],
          [Infinity, endpoint, 0]
        ]
      : [
          [3, 0, 0],
          [2.75, 1.5, -endpoint],
          [0.25, 0.25, 0],
          [0.25, 1 - 2 ** -24, 0],
          [0.25, 1, 1.25],
          [1.5, 2, 0],
          [1.5, 0.5, 2],
          [2.75, 1.5, endpoint],
          [1.5, 0.5, NaN],
          [0.25, 1, 0],
          [1.5, -0.25, 0],
          [1.5, 0.5, 1.25]
        ];
    const values = new Float32Array(rows.flat());
    const readGrid = addGridReadback(fixture, values, grid, mode);
    await fixture.run();
    const expected = getReferenceGridIndex(values, grid, mode);
    expect(await readGrid()).toMatchObject(expected);
  } finally {
    fixture.destroy();
  }
});

it('writes the invalid key when a normal displacement below the lower face underflows in cell units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {...LOWER_FACE_GRID, dimensions: [6, 1, 1]} as const;
    const readGrid = addGridReadback(fixture, LOWER_FACE_POSITIONS, grid, '3d');
    await fixture.run();
    expect(await readGrid()).toEqual({
      keys: [3, 3, 0xffffffff],
      indices: [1, 2, 0],
      offsets: [0, 0, 0, 0, 2, 2, 2]
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  '3d',
  'north',
  'south'
] as const)('preserves the float32 upper-face exclusion in ordinary %s mode', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const values = Float32Array.of(1, 0, 0);
    const readGrid = addGridReadback(fixture, values, ORDINARY_ROUNDING_GRID, mode, mode === '3d');
    const readExactGrid =
      mode === '3d'
        ? undefined
        : addGridReadback(fixture, values, ORDINARY_ROUNDING_GRID, mode, true);
    await fixture.run();
    expect(await readGrid()).toEqual({indices: [0], keys: [0xffffffff], offsets: [0, 0]});
    if (readExactGrid) {
      // The exact upper face is 1 + 2^-26, so x = 1 is still inside the raster.
      expect(await readExactGrid()).toEqual({indices: [0], keys: [0], offsets: [0, 1]});
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {cellSize: 2 ** 127, cellCount: 3},
  // Finer cells require more than 32 bits at the cell size's last place.
  {cellSize: 2 ** 119, cellCount: 768}
])('retains both rows in the last of $cellCount cells when the displacement overflows', async ({
  cellSize,
  cellCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: PointCloudGrid = {
      ...THREE_CELL_ENDPOINT_GRID,
      cellSize,
      dimensions: [cellCount, 1, 1]
    };
    const readGrid = addGridReadback(fixture, THREE_CELL_ENDPOINT_POSITIONS, grid, '3d');
    await fixture.run();
    expect(await readGrid()).toEqual({
      indices: [0, 1],
      keys: [cellCount - 1, cellCount - 1],
      offsets: [...Array(cellCount).fill(0), 2]
    });
  } finally {
    fixture.destroy();
  }
});
