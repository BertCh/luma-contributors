// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {CPUNetworkStopTourOperation} from '../../../src/gpu-network/stop-tour/cpu-network-stop-tour-operation';
import {GPUNetworkStopTour} from '../../../src/gpu-network/stop-tour/gpu-network-stop-tour';
import {
  GPUNetworkStopTourOperation,
  type NetworkStopTourOperationProps
} from '../../../src/gpu-network/stop-tour/gpu-network-stop-tour-operation';
import {addNetworkStopTourLegPathRecipe} from '../../../src/gpu-network/stop-tour/network-stop-tour-path-recipe';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';
import {
  DIRECTED_REVERSAL_COSTS,
  FIXED_ENDPOINT_COSTS,
  FIXED_ENDPOINT_OPTIMUM,
  TIED_INCUMBENT_COSTS,
  TIED_REVERSAL_COSTS,
  getExhaustiveStopTour,
  getLongReversalFixture,
  getRoundingFixture
} from './stop-tour-oracle';

const OPERATION_OUTPUT = {
  stopRows: 'ordered-rows',
  sourceStopIds: 'ordered-ids',
  stopNodes: 'ordered-nodes',
  cost: 'tour-cost',
  validity: 'tour-validity',
  status: {
    complete: 'tour-complete',
    converged: 'tour-converged',
    iterationCount: 'tour-iteration-count',
    iterationLimitReached: 'tour-iteration-limit',
    approximation: 'tour-approximation'
  }
};

function transposeCosts(costs: number[], count: number): number[] {
  return costs.map((_, index) => costs[(index % count) * count + Math.floor(index / count)]);
}

it('matches exhaustive permutations and the hand-proven optimum through GPU and CPU operations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tied = [0, 1, 1, 99, 99, 0, 2, 1, 99, 2, 0, 1, 99, 99, 99, 0];
  const sparse = [0, Infinity, 1, 9, NaN, 0, -1, 3, Infinity, 2, 0, 9, Infinity, 2, 3, 0];
  const infeasible = [0, Infinity, 1, Infinity, 0, 2, Infinity, 2, 0];
  for (const [stopCount, costs, direction] of [
    [5, FIXED_ENDPOINT_COSTS, 'target-to-start'],
    [4, tied, 'start-to-target'],
    [4, sparse, 'start-to-target'],
    [3, infeasible, 'start-to-target'],
    [2, [0, -0, Infinity, 0], 'start-to-target']
  ] as const) {
    const original = [...costs];
    const props: NetworkStopTourOperationProps = {
      stopCount,
      direction,
      costs: 'costs',
      startNodes: 'nodes',
      targetNodes: 'nodes',
      stopIds: 'ids',
      output: OPERATION_OUTPUT
    };
    const nodes = Uint32Array.from({length: stopCount}, (_, row) => 20 + row * 3);
    const ids = Uint32Array.from({length: stopCount}, (_, row) => 507 - row * 101);
    const inputs = {
      costs: {
        format: 'float32' as const,
        values: new Float32Array(
          direction === 'target-to-start' ? transposeCosts(original, stopCount) : original
        )
      },
      nodes: {format: 'uint32' as const, values: nodes},
      ids: {format: 'uint32' as const, values: ids}
    };
    const gpu = new GPUNetworkStopTourOperation(props);
    const outputs = Object.values(gpu.outputs).map(output => output.value);
    const gpuRows = await runOperationGraph(device, {inputs, operations: [gpu], outputs});
    const cpuRows = await runOperationGraph(device, {
      inputs,
      operations: [new CPUNetworkStopTourOperation(props)],
      outputs
    });
    expect(gpuRows).toEqual(cpuRows);
    const expected = getExhaustiveStopTour(original, stopCount);
    const valid = expected.order.length > 0;
    expect(gpuRows[OPERATION_OUTPUT.cost][0]).toBe(expected.cost);
    if (stopCount === 5) expect(gpuRows[OPERATION_OUTPUT.cost][0]).toBe(FIXED_ENDPOINT_OPTIMUM);
    const missing = Array(stopCount).fill(0xffffffff);
    expect([...gpuRows[OPERATION_OUTPUT.stopRows]]).toEqual(valid ? expected.order : missing);
    expect([...gpuRows[OPERATION_OUTPUT.stopNodes]]).toEqual(
      valid ? expected.order.map(row => nodes[row]) : missing
    );
    expect([...gpuRows[OPERATION_OUTPUT.sourceStopIds]]).toEqual(
      valid ? expected.order.map(row => ids[row]) : missing
    );
    expect(gpuRows[OPERATION_OUTPUT.validity][0]).toBe(Number(valid));
    expect(gpuRows[OPERATION_OUTPUT.status.complete][0]).toBe(1);
  }
});

function createTourDestinations(
  context: ReturnType<typeof createOracleContext>,
  stopCount: number
) {
  const {output} = context;
  return {
    stopRows: output('stop-rows', 'uint32', stopCount),
    sourceStopIds: output('stop-ids', 'uint32', stopCount),
    stopNodes: output('stop-nodes', 'uint32', stopCount),
    cost: output('tour-cost', 'float32'),
    validity: output('tour-validity', 'uint32'),
    status: {
      complete: output('tour-complete', 'uint32'),
      converged: output('tour-converged', 'uint32'),
      iterationCount: output('tour-iterations', 'uint32'),
      iterationLimitReached: output('tour-limit', 'uint32'),
      approximation: output('tour-approximation', 'uint32')
    }
  };
}

function createPathDestinations(
  context: ReturnType<typeof createOracleContext>,
  id: string,
  capacity: number
) {
  const {output} = context;
  return {
    ids: output(`${id}-ids`, 'uint32', capacity),
    nodeRows: output(`${id}-rows`, 'uint32', capacity),
    lineOffsets: output(`${id}-offsets`, 'uint32', 2),
    pathFound: output(`${id}-found`, 'uint32'),
    pathCosts: output(`${id}-cost`, 'float32'),
    status: {
      count: output(`${id}-count`, 'uint32'),
      requiredCount: output(`${id}-required`, 'uint32'),
      overflow: output(`${id}-overflow`, 'uint32')
    }
  };
}

it('rejects a harmful directed reversal, repairs an absent arc, and suppresses stale results on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, read, write} = context;
  try {
    const stopCount = 4;
    const costs = input('costs', 'float32', DIRECTED_REVERSAL_COSTS);
    const nodes = [11, 7, 23, 2];
    const startNodes = input('starts', 'uint32', nodes);
    const targetNodes = input('targets', 'uint32', nodes);
    const matrixConverged = input('matrix-converged', 'uint32', [1]);
    const matrixLimitReached = input('matrix-limit-reached', 'uint32', [0]);
    const sourceComplete = input('source-complete', 'uint32', [1]);
    const initialOrder = input('seed', 'uint32', [0, 1, 2, 3]);
    const output = createTourDestinations(context, stopCount);
    graph.add(
      new GPUNetworkStopTour({
        method: 'two-opt',
        maximumIterations: 1,
        output,
        initialOrder,
        matrix: {
          values: costs,
          startNodes,
          targetNodes,
          rowCount: stopCount,
          columnCount: stopCount,
          converged: matrixConverged,
          iterationLimitReached: matrixLimitReached,
          sourceComplete,
          direction: 'start-to-target',
          startsPerRow: 1
        }
      })
    );
    context.run();
    expect([...(await read(output.stopRows))]).toEqual([0, 1, 2, 3]);
    expect((await read(output.cost))[0]).toBe(19);
    expect((await read(output.status.iterationCount))[0]).toBe(1);
    expect((await read(output.status.converged))[0]).toBe(1);
    expect((await read(output.status.approximation))[0]).toBe(1);
    expect((await read(output.status.complete))[0]).toBe(0);

    const repairCosts = [...DIRECTED_REVERSAL_COSTS];
    repairCosts[1 * stopCount + 2] = Infinity;
    repairCosts[2 * stopCount + 1] = 8;
    write(costs, repairCosts);
    context.run();
    expect([...(await read(output.stopRows))]).toEqual([0, 2, 1, 3]);
    expect([...(await read(output.sourceStopIds))]).toEqual([11, 23, 7, 2]);
    expect((await read(output.cost))[0]).toBe(10);
    expect((await read(output.status.converged))[0]).toBe(0);
    expect((await read(output.status.iterationLimitReached))[0]).toBe(1);

    for (const [view, rejected, restored] of [
      [sourceComplete, [0], [1]],
      [matrixConverged, [0], [1]],
      [matrixLimitReached, [1], [0]],
      [targetNodes, [11, 23, 7, 2], nodes],
      [initialOrder, [0, 1, 1, 3], [0, 1, 2, 3]]
    ] as const) {
      write(view, [...rejected]);
      context.run();
      for (const destination of [output.stopRows, output.stopNodes, output.sourceStopIds]) {
        expect([...(await read(destination))]).toEqual(Array(stopCount).fill(0xffffffff));
      }
      expect((await read(output.cost))[0]).toBe(Infinity);
      expect((await read(output.validity))[0]).toBe(0);
      expect((await read(output.status.iterationCount))[0]).toBe(0);
      expect((await read(output.status.iterationLimitReached))[0]).toBe(0);
      write(view, [...restored]);
    }
    context.run();
    expect((await read(output.cost))[0]).toBe(10);
  } finally {
    context.destroy();
  }
});

it('matches two-opt CPU outputs for a wide reduction, equal-cost moves, and a zero budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const long = getLongReversalFixture();
  for (const {
    costs,
    stopCount,
    maximumIterations,
    seed,
    expectedCost,
    expectedOrder,
    expectedPasses,
    expectedConverged
  } of [
    {
      costs: long.costs,
      stopCount: long.stopCount,
      maximumIterations: 6,
      expectedCost: long.cost,
      expectedOrder: long.order,
      expectedPasses: 2,
      expectedConverged: 1
    },
    {
      costs: TIED_REVERSAL_COSTS,
      stopCount: 5,
      maximumIterations: 1,
      expectedCost: 10,
      expectedOrder: [0, 2, 1, 3, 4],
      expectedPasses: 1,
      expectedConverged: 0
    },
    {
      costs: TIED_INCUMBENT_COSTS,
      stopCount: 4,
      maximumIterations: 6,
      seed: [0, 2, 1, 3],
      expectedCost: 3,
      expectedOrder: [0, 2, 1, 3],
      expectedPasses: 1,
      expectedConverged: 1
    },
    {
      costs: getRoundingFixture(),
      stopCount: 4,
      maximumIterations: 0,
      expectedCost: 2 ** 24 + 2,
      expectedOrder: [0, 1, 2, 3],
      expectedPasses: 0,
      expectedConverged: 0
    }
  ]) {
    const props: NetworkStopTourOperationProps = {
      stopCount,
      costs: 'costs',
      startNodes: 'nodes',
      targetNodes: 'nodes',
      method: 'two-opt',
      maximumIterations,
      initialOrder: seed ? 'seed' : undefined,
      output: OPERATION_OUTPUT
    };
    const inputs = {
      costs: {format: 'float32' as const, values: Float32Array.from(costs)},
      nodes: {
        format: 'uint32' as const,
        values: Uint32Array.from({length: stopCount}, (_, row) => row)
      },
      ...(seed ? {seed: {format: 'uint32' as const, values: Uint32Array.from(seed)}} : {})
    };
    const gpu = new GPUNetworkStopTourOperation(props);
    const outputs = Object.values(gpu.outputs).map(output => output.value);
    const gpuRows = await runOperationGraph(device, {inputs, operations: [gpu], outputs});
    const cpuRows = await runOperationGraph(device, {
      inputs,
      operations: [new CPUNetworkStopTourOperation(props)],
      outputs
    });
    expect(gpuRows).toEqual(cpuRows);
    expect(gpuRows[OPERATION_OUTPUT.cost][0]).toBe(expectedCost);
    expect([...gpuRows[OPERATION_OUTPUT.stopRows]]).toEqual(expectedOrder);
    expect(gpuRows[OPERATION_OUTPUT.status.iterationCount][0]).toBe(expectedPasses);
    expect(gpuRows[OPERATION_OUTPUT.status.converged][0]).toBe(expectedConverged);
  }
});

it('runs the CPU graph operation with a pass budget above the GPU cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new CPUNetworkStopTourOperation({
    stopCount: 2,
    costs: 'costs',
    startNodes: 'nodes',
    targetNodes: 'nodes',
    method: 'two-opt',
    maximumIterations: 17,
    output: OPERATION_OUTPUT
  });
  const cost = OPERATION_OUTPUT.cost;
  const {converged, iterationCount} = OPERATION_OUTPUT.status;
  const rows = await runOperationGraph(device, {
    inputs: {
      costs: {format: 'float32', values: Float32Array.of(0, 6, Infinity, 0)},
      nodes: {format: 'uint32', values: Uint32Array.of(0, 1)}
    },
    operations: [operation],
    outputs: [cost, converged, iterationCount]
  });
  expect(rows[cost][0]).toBe(6);
  expect(rows[iterationCount][0]).toBe(1);
  expect(rows[converged][0]).toBe(1);
});

it('passes independent matrix budget evidence through both named graph operations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: NetworkStopTourOperationProps = {
    stopCount: 2,
    costs: 'costs',
    startNodes: 'nodes',
    targetNodes: 'nodes',
    matrixIterationLimitReached: 'matrix-limit',
    output: OPERATION_OUTPUT
  };
  const {validity, cost} = OPERATION_OUTPUT;
  const {complete, converged, iterationLimitReached} = OPERATION_OUTPUT.status;
  for (const Operation of [GPUNetworkStopTourOperation, CPUNetworkStopTourOperation]) {
    for (const stopped of [1, 0]) {
      const rows = await runOperationGraph(device, {
        inputs: {
          costs: {format: 'float32', values: Float32Array.of(0, 6, Infinity, 0)},
          nodes: {format: 'uint32', values: Uint32Array.of(0, 1)},
          'matrix-limit': {format: 'uint32', values: Uint32Array.of(stopped)}
        },
        operations: [new Operation(props)],
        outputs: [validity, cost, complete, converged, iterationLimitReached]
      });
      expect(rows[validity][0]).toBe(1 - stopped);
      expect(rows[cost][0]).toBe(stopped ? Infinity : 6);
      expect(rows[complete][0]).toBe(1 - stopped);
      expect(rows[converged][0]).toBe(1 - stopped);
      expect(rows[iterationLimitReached][0]).toBe(0);
    }
  }
});

it('distinguishes exact sums even when the deciding arc is a subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, read} = context;
  try {
    const starts = input('nodes', 'uint32', [0, 1, 2, 3]);
    const output = createTourDestinations(context, 4);
    graph.add(
      new GPUNetworkStopTour({
        matrix: {
          values: input('costs', 'float32', getRoundingFixture()),
          startNodes: starts,
          targetNodes: starts,
          rowCount: 4,
          columnCount: 4,
          startsPerRow: 1,
          direction: 'start-to-target'
        },
        output
      })
    );
    context.run();
    expect([...(await read(output.stopRows))]).toEqual([0, 2, 1, 3]);
    expect((await read(output.cost))[0]).toBe(2 ** 24);
  } finally {
    context.destroy();
  }
});

it('feeds the resident order of a real cost matrix into directed leg path extraction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const topology = {
      offsets: input('offsets', 'uint32', [0, 1, 2, 3, 4, 5, 5]),
      neighbors: input('neighbors', 'uint32', [1, 2, 3, 4, 5]),
      weights: input('weights', 'float32', [2, 3, 4, 5, 6])
    };
    const stopNodes = input('input-stops', 'uint32', [0, 4, 2, 5]);
    const matrix = new GPUNetworkCostMatrix({
      topology,
      startNodes: stopNodes,
      targetNodes: stopNodes,
      laneCount: 4,
      maximumIterations: 12,
      localIterations: 4,
      output: {
        costs: output('matrix-costs', 'float32', 16),
        status: {converged: output('matrix-converged', 'uint32')}
      }
    });
    graph.add(matrix);
    const tour = createTourDestinations(context, 4);
    graph.add(
      new GPUNetworkStopTour({
        matrix: matrix.result,
        stopIds: input('stop-identities', 'uint32', [92, 4, 53, 8]),
        output: tour
      })
    );
    const legs = [
      [0, 1, 2],
      [2, 3, 4],
      [4, 5]
    ];
    const paths = legs.map((_, legIndex) => {
      const path = createPathDestinations(context, `leg-${legIndex}`, 6);
      addNetworkStopTourLegPathRecipe(graph, {
        id: `tour-leg-${legIndex}`,
        tour,
        legIndex,
        topology,
        matrix: matrix.result,
        output: path,
        maximumPathLength: 6,
        maximumIterations: 12
      });
      return path;
    });
    context.run();
    expect([...(await read(tour.stopRows))]).toEqual([0, 2, 1, 3]);
    expect([...(await read(tour.sourceStopIds))]).toEqual([92, 53, 4, 8]);
    expect((await read(tour.cost))[0]).toBe(20);
    for (const [legIndex, path] of paths.entries()) {
      const expected = legs[legIndex];
      expect((await read(path.status.count))[0]).toBe(expected.length);
      expect((await read(path.status.overflow))[0]).toBe(0);
      expect((await read(path.pathFound))[0]).toBe(1);
      expect([...(await read(path.lineOffsets))]).toEqual([0, expected.length]);
      expect([...(await read(path.ids)).slice(0, expected.length)]).toEqual(expected);
      expect((await read(path.pathCosts))[0]).toBe([5, 9, 6][legIndex]);
    }
    write(topology.weights, [2, 3, Infinity, 5, 6]);
    context.run();
    expect((await read(tour.status.complete))[0]).toBe(1);
    expect((await read(tour.validity))[0]).toBe(0);
    for (const path of paths) {
      expect((await read(path.status.count))[0]).toBe(0);
      expect((await read(path.pathFound))[0]).toBe(0);
      expect((await read(path.pathCosts))[0]).toBe(Infinity);
      expect([...(await read(path.lineOffsets))]).toEqual([0, 0]);
    }
  } finally {
    context.destroy();
  }
});

it('distinguishes a truncated matrix search from a disconnected route using only its limit flag', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    const nodeCount = 400;
    const weights = Array<number>(nodeCount - 1).fill(1);
    const topology = {
      offsets: input(
        'chain-offsets',
        'uint32',
        Array.from({length: nodeCount + 1}, (_, node) => Math.min(node, nodeCount - 1))
      ),
      neighbors: input(
        'chain-neighbors',
        'uint32',
        Array.from({length: nodeCount - 1}, (_, edge) => edge + 1)
      ),
      weights: input('chain-weights', 'float32', weights)
    };
    const stopNodes = input('stops', 'uint32', [0, nodeCount - 1]);
    const iterationLimitReached = output('matrix-limit', 'uint32');
    const matrixCosts = output('matrix-costs', 'float32', 4);
    const matrix = new GPUNetworkCostMatrix({
      topology,
      startNodes: stopNodes,
      targetNodes: stopNodes,
      laneCount: 2,
      maximumIterations: 1,
      localIterations: 1,
      output: {costs: matrixCosts, status: {iterationLimitReached}}
    });
    graph.add(matrix);
    const result = matrix.result;
    expect(result.converged).toBeUndefined();
    expect(result.iterationLimitReached).toBe(iterationLimitReached);
    const tour = createTourDestinations(context, 2);
    graph.add(new GPUNetworkStopTour({matrix: result, output: tour}));

    context.run();
    expect((await read(matrixCosts))[1]).toBe(Infinity);
    expect((await read(iterationLimitReached))[0]).toBe(1);
    expect((await read(tour.validity))[0]).toBe(0);
    expect((await read(tour.status.complete))[0]).toBe(0);
    expect((await read(tour.status.converged))[0]).toBe(0);

    // Closing the first arc leaves both stop seeds unable to advance. The same infinite
    // matrix entry now certifies that no leg exists, even at a one-round search budget.
    weights[0] = Infinity;
    write(topology.weights, weights);
    context.run();
    expect((await read(matrixCosts))[1]).toBe(Infinity);
    expect((await read(iterationLimitReached))[0]).toBe(0);
    expect((await read(tour.validity))[0]).toBe(0);
    expect((await read(tour.status.complete))[0]).toBe(1);
    expect((await read(tour.status.converged))[0]).toBe(1);
  } finally {
    context.destroy();
  }
});

it('reconstructs the reverse CSR leg with its reverse-rounded cost and the travel-order prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read} = context;
  try {
    // Physical path 0 -> 1 -> 2 -> 3. Forward accumulation yields 3 + 2 ulps of 1.
    // Reverse accumulation yields 3 + 4 ulps of 1 after the last tie rounds upward.
    const unit = 2 ** -23;
    const topology = {
      offsets: input('reverse-offsets', 'uint32', [0, 0, 1, 2, 3]),
      neighbors: input('reverse-neighbors', 'uint32', [0, 1, 2]),
      weights: input('reverse-weights', 'float32', [1 + unit, 1, 1 + 2 * unit])
    };
    const stopNodes = input('matrix-stops', 'uint32', [0, 3]);
    const cutoff = input('matrix-cutoff', 'float32', [3 + 4 * unit]);
    const matrix = new GPUNetworkCostMatrix({
      topology,
      startNodes: stopNodes,
      targetNodes: stopNodes,
      laneCount: 2,
      direction: 'target-to-start',
      costLimit: cutoff,
      maximumIterations: 12,
      localIterations: 4,
      output: {
        costs: output('reverse-matrix', 'float32', 4),
        status: {converged: output('matrix-converged', 'uint32')}
      }
    });
    graph.add(matrix);
    const tour = createTourDestinations(context, 2);
    graph.add(new GPUNetworkStopTour({matrix: matrix.result, output: tour}));
    const nodeIds = input('network-ids', 'uint32', [101, 105, 202, 301]);
    const paths = [4, 2].map(capacity => {
      const id = `reverse-leg-${capacity}`;
      const path = createPathDestinations(context, id, capacity);
      addNetworkStopTourLegPathRecipe(graph, {
        id,
        tour,
        legIndex: 0,
        topology,
        matrix: matrix.result,
        nodeIds,
        output: path,
        maximumPathLength: 4,
        maximumIterations: 12
      });
      return path;
    });
    context.run();
    const expectedCost = 3 + 4 * unit;
    expect((await read(matrix.result.values))[2]).toBe(expectedCost);
    expect((await read(tour.cost))[0]).toBe(expectedCost);
    for (const path of paths) {
      const capacity = path.ids.length;
      expect((await read(path.pathFound))[0]).toBe(1);
      expect((await read(path.pathCosts))[0]).toBe(expectedCost);
      expect([...(await read(path.ids))]).toEqual([101, 105, 202, 301].slice(0, capacity));
      expect([...(await read(path.nodeRows))]).toEqual([0, 1, 2, 3].slice(0, capacity));
      expect([...(await read(path.lineOffsets))]).toEqual([0, 4]);
      expect((await read(path.status.requiredCount))[0]).toBe(4);
      expect((await read(path.status.count))[0]).toBe(capacity);
      expect((await read(path.status.overflow))[0]).toBe(Number(capacity < 4));
    }
  } finally {
    context.destroy();
  }
});

it('gates path extraction on each replay while reachable endpoint rows stay unchanged', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, read, write} = context;
  try {
    const tour = {
      stopNodes: input('leg-endpoints', 'uint32', [0, 2]),
      validity: input('leg-validity', 'uint32', [1])
    };
    const topology = {
      offsets: input('offsets', 'uint32', [0, 1, 2, 2]),
      neighbors: input('neighbors', 'uint32', [1, 2]),
      weights: input('weights', 'float32', [2, 3])
    };
    const output = createPathDestinations(context, 'gated-leg', 3);
    addNetworkStopTourLegPathRecipe(graph, {
      tour,
      legIndex: 0,
      topology,
      output,
      maximumPathLength: 3,
      maximumIterations: 12
    });
    for (const validity of [1, 0, 1]) {
      write(tour.validity, [validity]);
      context.run();
      expect([...(await read(tour.stopNodes))]).toEqual([0, 2]);
      expect((await read(output.pathFound))[0]).toBe(validity);
      expect((await read(output.pathCosts))[0]).toBe(validity ? 5 : Infinity);
      expect((await read(output.status.count))[0]).toBe(validity ? 3 : 0);
      expect([...(await read(output.lineOffsets))]).toEqual([0, validity ? 3 : 0]);
      if (validity) expect([...(await read(output.ids))]).toEqual([0, 1, 2]);
    }
  } finally {
    context.destroy();
  }
});
