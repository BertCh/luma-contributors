// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUPointCloudICP} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {GPUPointCloudNeighborhoods} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods';
import {
  type PointCloudGrid,
  validatePointCloudSearchGrid
} from '../../src/pointcloud-analysis/operations/pointcloud-grid-index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';
import {
  ENDPOINT_GRID_CASES,
  ENDPOINT_NEIGHBOR_CAPACITY,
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

it.each(ENDPOINT_GRID_CASES)('derives inclusive neighbors and ICP matches at $name', ({endpoint}) => {
  const missing = 0xffffffff;
  const missingDistance = 0x7f7fffff;
  expect(getExhaustiveEndpointNeighborhoods(getEndpointPositions(endpoint))).toEqual({
    indices: [3, 1, 0, 3, ...Array(10).fill(missing)],
    squaredDistanceWords: [
      0, 0x3f800000, 0x3f800000, 0x3f800000, ...Array(10).fill(missingDistance)
    ],
    counts: [3, 2, 0, 0, 0, 0, 0],
    status: [2, 0, 0, 1, 1, 1, 1]
  });
  const {source, target} = getEndpointCorrespondencePoints(endpoint);
  expect(getExhaustiveEndpointCorrespondence(source, target)).toEqual({
    mask: [1, 1, 0],
    count: 2,
    residual: Math.SQRT1_2 / 2
  });
});

it('places the overflowing positive displacement in cell three and rejects the upper face', () => {
  const grid = {
    origin: [-MAXIMUM_FINITE_FLOAT32, 0, 0],
    cellSize: MAXIMUM_FINITE_FLOAT32,
    dimensions: [2, 1, 1]
  } as const;
  const endpoint = MAXIMUM_FINITE_FLOAT32;
  const values = Float32Array.of(endpoint, 0, 0, -endpoint, 0, 0, 0, 0, 0);
  expect(getReferenceGridIndex(values, grid, '3d')).toEqual({
    indices: [1, 2, 0],
    offsets: [0, 1, 2]
  });
  expect(
    getReferenceGridIndex(values, {...grid, cellSize: 2 ** 127, dimensions: [6, 1, 1]}, '3d')
  ).toEqual({indices: [1, 2, 0], offsets: [0, 1, 2, 2, 3, 3, 3]});
});

it('pins the last cell and exact correspondence at the three-cell overflow midpoint', () => {
  const endpoint = MAXIMUM_FINITE_FLOAT32;
  const {origin, cellSize, dimensions} = THREE_CELL_ENDPOINT_GRID;
  const positions = THREE_CELL_ENDPOINT_POSITIONS;
  expect((endpoint - origin[0]) / cellSize).toBe(3 - 2 ** -23);
  expect(getReferenceGridIndex(positions, THREE_CELL_ENDPOINT_GRID, '3d').offsets).toEqual([
    0, 0, 0, 2
  ]);
  const roundedHalf = Math.fround(endpoint * 0.5 - origin[0] * 0.5);
  expect((2 * roundedHalf) / cellSize).toBe(dimensions[0]);
  expect(getExhaustiveEndpointNeighborhoods(positions, Uint32Array.of(0, 1))).toEqual({
    indices: [1, 0xffffffff, 0, 0xffffffff],
    squaredDistanceWords: [0, 0x7f7fffff, 0, 0x7f7fffff],
    counts: [1, 1],
    status: [0, 0]
  });
  expect(getExhaustiveEndpointCorrespondence(positions, positions)).toEqual({
    mask: [1, 1],
    count: 2,
    residual: 0
  });
});

it('pins the ICP cutoff target in cell four and an inlier at distance one', () => {
  const {source, target, grid} = ICP_CANCELLATION_CASE;
  const roundedDisplacement = Math.fround(source[0] - grid.origin[0]);
  expect(Math.floor(Math.fround(roundedDisplacement + ENDPOINT_RADIUS) / grid.cellSize) + 1).toBe(1);
  const cutoffPosition = Math.fround(source[0] + ENDPOINT_RADIUS);
  expect((cutoffPosition - grid.origin[0]) / grid.cellSize).toBe(4);
  expect(getReferenceGridIndex(target, grid, '3d').offsets).toEqual([0, 0, 0, 0, 0, 1, 1, 1, 1]);
  expect(getExhaustiveEndpointCorrespondence(source, target)).toEqual({
    mask: [1],
    count: 1,
    residual: 1
  });
});

it('rejects a point whose lower-face displacement rounds to negative zero only after division', () => {
  const grid = {...ENDPOINT_GRID_CASES[0].grid, dimensions: [6, 1, 1]} as const;
  expect(Math.fround(LOWER_FACE_POSITIONS[1] / grid.cellSize)).toBe(-0);
  expect(getReferenceGridIndex(LOWER_FACE_POSITIONS, grid, '3d')).toEqual({
    indices: [1, 2, 0],
    offsets: [0, 0, 0, 0, 2, 2, 2]
  });
});

it.each(['3d', 'north', 'south'] as const)(
  'distinguishes ordinary float32 rounding from exact membership in %s mode',
  mode => {
    const positions = Float32Array.of(1, 0, 0);
    expect(getReferenceGridIndex(positions, ORDINARY_ROUNDING_GRID, mode).offsets).toEqual([0, 1]);
    expect(Math.fround(positions[0] - ORDINARY_ROUNDING_GRID.origin[0])).toBe(1);
  }
);

it('accepts both finite endpoint origins and names each search-grid refusal', () => {
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 3, 3]} as const;
  const check = (candidate: PointCloudGrid) =>
    validatePointCloudSearchGrid('gpu-pointcloud-icp', 'targetGrid', candidate);
  expect(() =>
    check({...grid, origin: [MAXIMUM_FINITE_FLOAT32, -MAXIMUM_FINITE_FLOAT32, 0]})
  ).not.toThrow();
  expect(() => check({...grid, cellSize: MAXIMUM_FINITE_FLOAT32})).not.toThrow();
  const invalidCases: readonly [PointCloudGrid, string][] = [
    [
      {...grid, origin: [0, 0] as unknown as PointCloudGrid['origin']},
      'origin must hold exactly three populated entries'
    ],
    [
      {...grid, dimensions: [2, 2] as unknown as PointCloudGrid['dimensions']},
      'dimensions must hold exactly three populated entries'
    ],
    [
      {...grid, origin: [2 ** 128, 0, 0]},
      'origin coordinates must remain finite when converted to float32'
    ],
    [
      {...grid, dimensions: [2 ** 24 + 1, 1, 1]},
      'dimensions[0] must be an integer in [1, 16777216]'
    ],
    [{...grid, cellSize: 2 ** 128}, 'cellSize must be a finite number in [-Infinity, Infinity]'],
    [{...grid, cellSize: 2 ** -150}, 'cellSize must be positive in float32'],
    [{...grid, dimensions: [65536, 65536, 1]}, ' cell count must be at most 4294967294']
  ];
  for (const [candidate, message] of invalidCases) {
    const separator = message.startsWith(' ') ? '' : '.';
    expect(() => check(candidate)).toThrow(`gpu-pointcloud-icp targetGrid${separator}${message}`);
  }
});

it('uses the same guarded coordinate in ICP keys and both sides of every match window', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUPointCloudICP({
      source: createTransientView(graph, 'source', 'float32x3', 3),
      target: createTransientView(graph, 'target-positions', 'float32x3', 3),
      maximumDistance: ENDPOINT_RADIUS,
      maximumIterations: 1,
      targetGrid: ENDPOINT_GRID_CASES[0].grid,
      output: {
        transform: createTransientView(graph, 'transform', 'float32', 16),
        history: createTransientView(graph, 'history', 'float32x3', 1),
        inlierMask: createTransientView(graph, 'inlier-mask', 'uint32', 3),
        status: createTransientView(graph, 'status', 'uint32', 1)
      }
    });
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    const key = kernels.find(kernel => kernel.id.endsWith('-target-index-keys'));
    expect(key?.source).toMatch(/let coordinate=getPointCloudGridMemberCoordinate\(position,[^;]+\);/);
    expect(key?.source).toContain(
      'return getPointCloudGridWideCoordinate(positionWord, originWord, cellSizeWord);'
    );
    expect(key?.source).toContain('divideUint64ByUint32(displacement, sizeSignificand).quotient.y');
    expect(key?.source).toContain('getScaledQuotient(displacement, cellSize, 1.0, 0)');
    const windows = kernels.filter(kernel => kernel.id.includes('-match-'));
    expect(windows).toHaveLength(2);
    for (const {source} of windows) {
      expect(source).toContain('fn getPointCloudGridAxisCoordinate(');
      expect(source).toContain('let cutoffPosition = position + cutoffOffset;');
      expect(source).toContain('return min(relativeBound, cutoffBound);');
      expect(source).toContain('return max(relativeBound, cutoffBound);');
      expect(source).toMatch(
        /let lower=vec3i\(clamp\(floor\(getPointCloudGridWindowCoordinate\(position,[^;]+,-maximumDistance\)/
      );
      expect(source).toMatch(
        /let upper=vec3i\(clamp\(floor\(getPointCloudGridWindowCoordinate\(position,[^;]+,maximumDistance\)/
      );
    }
  } finally {
    device.destroy();
  }
});

it.each(['serial', 'cooperative', 'cooperative-wide'] as const)(
  'uses the same runtime coordinate for %s neighborhood keys, queries, and status',
  strategy => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const contributor = new GPUPointCloudNeighborhoods({
        positions: createTransientView(graph, 'positions', 'float32x3', 3),
        radius: ENDPOINT_RADIUS,
        capacity: ENDPOINT_NEIGHBOR_CAPACITY,
        strategy,
        grid: ENDPOINT_GRID_CASES[0].grid,
        gridParameters: createTransientView(graph, 'grid-parameters', 'float32', 4),
        output: {
          indices: createTransientView(graph, 'indices', 'uint32', 6),
          squaredDistances: createTransientView(graph, 'distances', 'float32', 6),
          counts: createTransientView(graph, 'counts', 'uint32', 3),
          status: createTransientView(graph, 'status', 'uint32', 3)
        }
      });
      const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      const shaderIds = [`${contributor.id}-grid-keys`, contributor.id, `${contributor.id}-status`];
      for (const id of shaderIds) {
        const kernel = kernels.find(candidate => candidate.id === id);
        expect(kernel?.source).toContain('fn getPointCloudGridAxisCoordinate(');
        expect(kernel?.source).toContain('if (any(position < origin)) { return vec3f(-1.0); }');
        expect(kernel?.source).toContain(
          'getPointCloudGridMemberCoordinate(position,vec3f(readGridParameters(0u),readGridParameters(1u),readGridParameters(2u)),readGridParameters(3u))'
        );
        expect(kernel?.source).toContain('bitcast<vec3u>(position) & vec3u(0x7f800000u)');
      }
    } finally {
      device.destroy();
    }
  }
);
