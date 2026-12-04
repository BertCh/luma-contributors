// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUPointPatternIndices,
  type GPUPointPatternIndicesOutput
} from '../../../src/dataframe-analysis/pair-statistics/gpu-point-pattern-indices';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computePointPatternIndicesOnCPU} from './point-pattern-indices-oracle';
import {
  getPointPatternNeighborsByEnumeration,
  MISSING_NEIGHBOR,
  POINT_PATTERN_OVERFLOW_BOUNDS,
  POINT_PATTERN_OVERFLOW_POSITIONS,
  POINT_PATTERN_WALK_BOUNDS,
  POINT_PATTERN_WALK_MASK,
  POINT_PATTERN_WALK_POSITIONS
} from './point-pattern-neighbor-walk-reference';

it('enumerates distinct accepted rows, including coincident points and window endpoints', () => {
  const result = getPointPatternNeighborsByEnumeration(
    POINT_PATTERN_WALK_POSITIONS,
    POINT_PATTERN_WALK_BOUNDS,
    POINT_PATTERN_WALK_MASK
  );
  expect(result.includedRows).toEqual([0, 1, 2, 4, 5, 8]);
  expect(result.neighborIds).toEqual([
    2,
    2,
    0,
    MISSING_NEIGHBOR,
    8,
    4,
    MISSING_NEIGHBOR,
    MISSING_NEIGHBOR,
    4
  ]);
  expect(result.neighborDistances).toEqual([1, 1, 1, NaN, 0, 4, NaN, NaN, 0]);
  expect(
    getPointPatternNeighborsByEnumeration(Float32Array.of(0, 0), POINT_PATTERN_WALK_BOUNDS)
      .neighborIds
  ).toEqual([MISSING_NEIGHBOR]);
});

it('enumerates finite nearest neighbors while admitting an isolated row with overflowing distances', () => {
  const result = getPointPatternNeighborsByEnumeration(
    POINT_PATTERN_OVERFLOW_POSITIONS,
    POINT_PATTERN_OVERFLOW_BOUNDS
  );
  expect(result.includedRows).toEqual([0, 1, 2, 3, 4]);
  expect(result.neighborIds).toEqual([1, 0, 3, 2, MISSING_NEIGHBOR]);
  expect(result.neighborDistances.slice(0, 2)).toEqual([1, 1]);
  expect(result.neighborDistances[4]).toBeNaN();
});

it('keeps both points in the Clark–Evans population above the finite distance ceiling', () => {
  const positions = Float32Array.of(0, 0, 1.8e19, 0);
  const bounds = [0, 0, 2e19, 1] as const;
  const squaredDistance = Math.fround(positions[2] ** 2);
  expect(Number.isFinite(squaredDistance)).toBe(true);
  expect(squaredDistance).toBeGreaterThan(Math.fround(3e38));
  const population = getPointPatternNeighborsByEnumeration(positions, bounds);
  const oracle = computePointPatternIndicesOnCPU(
    {positions},
    {bounds, clarkEvansCorrection: 'none'}
  );
  expect(population.neighborIds).toEqual([MISSING_NEIGHBOR, MISSING_NEIGHBOR]);
  expect(oracle.nearestNeighborIds).toEqual(population.neighborIds);
  expect(oracle.nearestNeighborDistances).toEqual([NaN, NaN]);
  const [count, observed, expected, ratio, standardError, zScore, pValue] = oracle.clarkEvans;
  expect(count).toBe(2);
  expect([observed, ratio, zScore, pValue]).toEqual([NaN, NaN, NaN, NaN]);
  expect(expected).toBeGreaterThan(0);
  expect(standardError).toBeGreaterThan(0);
});

it('rejects overlapping results and permits disjoint allocations across dispatches', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const backing = createTransientView(graph, 'shared-outputs', 'uint32', 128).buffer;
    const nearestNeighborIds = graph.createDataView(backing, {format: 'uint32', length: 4});
    const quadratCounts = graph.createDataView(backing, {
      format: 'uint32',
      length: 4,
      byteOffset: 16
    });
    const base = {
      id: 'point-pattern-alias',
      positions: createTransientView(graph, 'positions', 'float32x2', 4),
      parameters: createTransientView(graph, 'parameters', 'float32', 8),
      gridSize: [2, 2] as const,
      quadratGrid: [2, 2] as const,
      output: {nearestNeighborIds, quadratCounts}
    };
    const createContributor = (output: GPUPointPatternIndicesOutput) =>
      new GPUPointPatternIndices({...base, output});
    expect(() =>
      createContributor({nearestNeighborIds, quadratCounts: nearestNeighborIds})
    ).toThrow(
      /^point-pattern-alias output\.nearestNeighborIds chunk 0 and output\.quadratCounts chunk 0 logical byte ranges must not overlap$/
    );
    const overlappingCounts = graph.createDataView(backing, {
      format: 'uint32',
      length: 4,
      byteOffset: 4
    });
    expect(() => createContributor({nearestNeighborIds, quadratCounts: overlappingCounts})).toThrow(
      /output\.nearestNeighborIds chunk 0 and output\.quadratCounts chunk 0 logical byte ranges/
    );

    const adjacentDistances = graph.createDataView(backing, {
      format: 'float32',
      length: 4,
      byteOffset: 32
    });
    expect(() =>
      createContributor({...base.output, nearestNeighborDistances: adjacentDistances})
    ).toThrow(
      /^point-pattern-alias output\.nearestNeighborDistances chunk 0 and output\.nearestNeighborIds chunk 0 aligned binding byte ranges must not overlap$/
    );
    const sharedStatistics = graph.createDataView(backing, {
      format: 'float32',
      length: 7,
      byteOffset: 256
    });
    expect(() => createContributor({...base.output, quadratStatistics: sharedStatistics})).toThrow(
      /^point-pattern-alias output\.quadratStatistics must not share a buffer with read-only output\.quadratCounts in one dispatch$/
    );

    const nearestNeighborDistances = graph.createDataView(backing, {
      format: 'float32',
      length: 4,
      byteOffset: 256
    });
    const quadratStatistics = createTransientView(graph, 'quadrat-statistics', 'float32', 7);
    const contributor = createContributor({
      ...base.output,
      nearestNeighborDistances,
      quadratStatistics
    });
    const nodeIds = contributor.getCommandNodes(graph).map(node => node.id);
    expect(nodeIds).toContain('point-pattern-alias-nearest');
    expect(nodeIds).toContain('point-pattern-alias-quadrat-counts');
    expect(nodeIds).toContain('point-pattern-alias-quadrat-statistics');
  } finally {
    device.destroy();
  }
});

it('refuses invalid index shapes and uses the validated shape after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const gridSize: [number, number] = [8, 4];
    const output = {nearestNeighborIds: createTransientView(graph, 'ids', 'uint32', 9)};
    const props = {
      id: 'indexed-pattern',
      positions: createTransientView(graph, 'positions', 'float32x2', 9),
      parameters: createTransientView(graph, 'parameters', 'float32', 8),
      gridSize,
      output
    };
    const wrongMask = createTransientView(graph, 'wrong-mask', 'uint32', 8);
    const wrongIds = createTransientView(graph, 'short-ids', 'uint32', 8);
    expect(() => new GPUPointPatternIndices({...props, output: undefined as never})).toThrow(
      /^indexed-pattern output needs at least one view$/
    );
    expect(() => new GPUPointPatternIndices({...props, quadratGrid: 42 as never})).toThrow(
      /^indexed-pattern quadratGrid needs output\.quadratCounts, output\.quadratAreas or output\.quadratStatistics$/
    );
    const quadratCounts = createTransientView(graph, 'quadrat-counts', 'uint32', 4);
    expect(
      () =>
        new GPUPointPatternIndices({
          ...props,
          quadratGrid: 42 as never,
          output: {quadratCounts}
        })
    ).toThrow(
      /^indexed-pattern quadratGrid must be two positive integers with columns \* rows <= 65536$/
    );
    expect(() => new GPUPointPatternIndices({...props, gridSize: 42 as never})).toThrow(
      /^indexed-pattern gridSize must be two positive integers with columns \* rows < 2\^24 \(16777216\)$/
    );
    for (const invalidGrid of [
      [0, 4],
      [4096, 4096]
    ] as const) {
      expect(() => new GPUPointPatternIndices({...props, gridSize: invalidGrid})).toThrow(
        /^indexed-pattern gridSize must be two positive integers with columns \* rows < 2\^24 \(16777216\)/
      );
    }
    expect(() => new GPUPointPatternIndices({...props, mask: wrongMask})).toThrow(
      /^indexed-pattern mask length 8 must equal positions length \(9\)/
    );
    expect(
      () => new GPUPointPatternIndices({...props, output: {nearestNeighborIds: wrongIds}})
    ).toThrow(
      /^indexed-pattern output\.nearestNeighborIds length 8 must equal positions length \(9\)/
    );

    const contributor = new GPUPointPatternIndices(props);
    const outputIds = output.nearestNeighborIds;
    gridSize[0] = 1;
    output.nearestNeighborIds = wrongIds;
    expect(contributor.props.output.nearestNeighborIds).toBe(outputIds);
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    const cellTotal = kernels.find(kernel => kernel.id === 'indexed-pattern-cell-total');
    expect(cellTotal?.operation).toBe('PointNeighborGridIndex');
    expect(cellTotal?.source).toContain('gridOverflow[gridOverflowOffset] = 0u');
    const nearest = kernels.find(kernel => kernel.id === 'indexed-pattern-nearest')!;
    expect(() => new WgslReflect(nearest.source)).not.toThrow();
    expect(nearest.source).toContain('const COLUMNS: u32 = 8u;');
    expect(nearest.source).toContain('let radiusSquared = 0.0;');
    expect(nearest.source).toContain('max(queryColumn, lastColumn - queryColumn)');
    expect(nearest.source).toContain('bestSquared < safeClearance * safeClearance');
    const componentGuard = nearest.source.indexOf(
      'if (maximumComponent > MAXIMUM_DISTANCE_COMPONENT)'
    );
    const sumGuard = nearest.source.indexOf(
      'if (halfX * halfX + halfY * halfY > MAXIMUM_QUARTER_SQUARED_DISTANCE)'
    );
    const candidateSquared = nearest.source.indexOf(
      'let distanceSquared = deltaX * deltaX + deltaY * deltaY;'
    );
    expect(componentGuard).toBeGreaterThanOrEqual(0);
    expect(sumGuard).toBeGreaterThan(componentGuard);
    expect(candidateSquared).toBeGreaterThan(sumGuard);
    expect(nearest.source).toContain('distanceSquared == bestSquared && neighbor < bestId');
  } finally {
    device.destroy();
  }
});
