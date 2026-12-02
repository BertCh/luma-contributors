// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUKernelFlowSmoothing} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {GPUMapMatchedEdgeVolumes} from '../../../src/gpu-network/flow-aggregation/gpu-map-matched-edge-volumes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';

it('certifies matched transitions only after traversal loss clears on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const edges = input('edges', 'uint32', [0, 1]);
    const counts = input('counts', 'uint32', [3]);
    const traversalLoss = output('traversal-loss', 'uint32');
    const transitionStatus = {
      count: output('count', 'uint32'),
      overflow: output('overflow', 'uint32'),
      candidateOverflow: output('candidate-overflow', 'uint32'),
      pairOverflow: output('pair-overflow', 'uint32')
    };
    const origins = output('origins', 'uint32');
    const destinations = output('destinations', 'uint32');
    const weights = output('weights', 'float32');
    graph.add(
      new GPUMapMatchedEdgeVolumes({
        traversedEdges: {edges, counts, completeness: 'known-complete'},
        trackCount: 1,
        traversedEdgeCapacity: 2,
        edgeCount: 3,
        transitionPairCapacity: 4,
        output: {
          edgeVolumes: output('volumes', 'uint32', 3),
          status: {candidateOverflow: traversalLoss},
          transitions: {
            ids: output('ids', 'uint32'),
            flowOriginZoneIds: origins,
            flowDestinationZoneIds: destinations,
            flowWeights: weights,
            status: transitionStatus
          }
        }
      })
    );
    const smoothed = output('smoothed', 'float32', 9);
    const complete = output('complete', 'uint32');
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', [0, 0, 1, 0, 2, 0]),
        locationWeights: input('locations', 'float32', [1, 1, 1]),
        parameters: input('parameters', 'float32', [0, 0.5, 0, 0]),
        flows: {
          kind: 'pairs',
          originZoneIds: origins,
          destinationZoneIds: destinations,
          weights,
          status: transitionStatus
        },
        output: {smoothed, status: {complete}}
      })
    );
    for (const count of [3, 2]) {
      write(counts, [count]);
      context.run();
      const loss = Number(count > 2);
      expect(await read(traversalLoss)).toEqual([loss]);
      expect(await read(transitionStatus.candidateOverflow)).toEqual([loss]);
      expect(await read(transitionStatus.pairOverflow)).toEqual([0]);
      expect(await read(transitionStatus.overflow)).toEqual([0]);
      expect(await read(transitionStatus.count)).toEqual([1]);
      expect(await read(complete)).toEqual([1 - loss]);
      expect(await read(smoothed)).toEqual([0, 1, 0, 0, 0, 0, 0, 0, 0]);
    }
  } finally {
    context.destroy();
  }
});

it.each([
  false,
  true
])('honors a live producer certificate with output status %s', async withStatus => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const inputComplete = input('input-complete', 'uint32', [0]);
    const complete = withStatus ? output('complete', 'uint32') : undefined;
    const smoothed = output('smoothed', 'float32', 4);
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', [0, 0, 1, 0]),
        locationWeights: input('locations', 'float32', [1, 1]),
        parameters: input('parameters', 'float32', [0, 0.5, 0, 0]),
        flows: {
          kind: 'pairs',
          originZoneIds: input('origins', 'uint32', [0]),
          destinationZoneIds: input('destinations', 'uint32', [1]),
          weights: input('weights', 'float32', [2]),
          status: {
            count: input('count', 'uint32', [1]),
            overflow: input('overflow', 'uint32', [0]),
            candidateOverflow: input('candidate-overflow', 'uint32', [0]),
            complete: inputComplete
          }
        },
        output: {smoothed, ...(complete ? {status: {complete}} : {})}
      })
    );
    for (const certified of [0, 1, 0]) {
      write(inputComplete, [certified]);
      context.run();
      if (complete) expect(await read(complete)).toEqual([certified]);
      expect(await read(smoothed)).toEqual(
        withStatus || certified ? [0, 2, 0, 0] : [NaN, NaN, NaN, NaN]
      );
    }
  } finally {
    context.destroy();
  }
});

const LARGE_FLOW = 2 ** 127;

it.each([
  {
    scenario: 'origin numerator overflow',
    positions: [0, 0, 0, 0],
    matrix: [LARGE_FLOW, LARGE_FLOW, LARGE_FLOW, LARGE_FLOW],
    neighborhoodSize: 2
  },
  {
    scenario: 'destination numerator overflow',
    // The first origin is isolated. Its two large values are only summed in the destination pass.
    positions: [0, 0, 1, 0, 1, 0],
    matrix: [0, LARGE_FLOW, LARGE_FLOW, 0, 0, 0, 0, 0, 0],
    neighborhoodSize: 0
  },
  {
    scenario: 'cancelling origin flows',
    positions: [0, 0, 0, 0, 0, 0],
    matrix: [LARGE_FLOW, -LARGE_FLOW, 3 * (1 + 2 ** -13) * 2 ** -126].flatMap(value =>
      Array(3).fill(value)
    ),
    neighborhoodSize: 3,
    expected: Array(9).fill((1 + 2 ** -13) * 2 ** -126)
  }
])('keeps a representable mean with $scenario', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  try {
    const smoothed = output('smoothed', 'float32', fixture.matrix.length);
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input('positions', 'float32x2', fixture.positions),
        locationWeights: input('locations', 'float32', Array(fixture.positions.length / 2).fill(1)),
        parameters: input('parameters', 'float32', [fixture.neighborhoodSize, 0.5, 0, 0]),
        flows: {kind: 'matrix', matrix: input('matrix', 'float32', fixture.matrix)},
        output: {smoothed}
      })
    );
    context.run();
    expect(await read(smoothed)).toEqual(fixture.expected ?? fixture.matrix);
  } finally {
    context.destroy();
  }
});

it.each([
  1, 1.5
])('selects the exact threshold radius with a second weight of %s', async secondWeight => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  const distances = [0, 1, 2, 3];
  const radiiExpected = [2, 1, 2, 3];
  try {
    const radii = output('radii', 'float32', 4);
    const smoothed = output('smoothed', 'float32', 16);
    const matrix = Array(16).fill(0);
    matrix[3] = 12;
    graph.add(
      new GPUKernelFlowSmoothing({
        positions: input(
          'positions',
          'float32x2',
          distances.flatMap(distance => [distance, 0])
        ),
        locationWeights: input('locations', 'float32', [2 ** 24, secondWeight, 1, 4]),
        parameters: input('parameters', 'float32', [2 ** 24 + 2, 0.5, 0, 0]),
        flows: {kind: 'matrix', matrix: input('matrix', 'float32', matrix)},
        output: {smoothed, radii}
      })
    );
    context.run();
    expect(await read(radii)).toEqual(radiiExpected);
    const kernel = radiiExpected.map((radius, center) => {
      const weights = distances.map(neighbor => {
        const distance = Math.abs(center - neighbor);
        return distance <= radius ? Math.exp(-0.5 * (distance / (0.5 * radius)) ** 2) : 0;
      });
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      return weights.map(weight => weight / total);
    });
    const expected = kernel.flatMap(origin =>
      kernel.map(destination => origin[0] * destination[3] * matrix[3])
    );
    const actual = await read(smoothed);
    actual.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 5));
    expect(actual[0]).toBe(0);
  } finally {
    context.destroy();
  }
});
