// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUNetworkPathExtraction} from '../../../src/gpu-network/network-analysis/gpu-network-path-extraction';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/gpu-network-reachability';
import {
  CPUNetworkStopTourOperation,
  computeNetworkStopTourOnCPU
} from '../../../src/gpu-network/stop-tour/cpu-network-stop-tour-operation';
import {
  GPUNetworkStopTourOperation,
  type NetworkStopTourOperationProps
} from '../../../src/gpu-network/stop-tour/gpu-network-stop-tour-operation';
import {
  GPUNetworkStopTour,
  type GPUNetworkStopTourProps
} from '../../../src/gpu-network/stop-tour/gpu-network-stop-tour';
import {addNetworkStopTourLegPathRecipe} from '../../../src/gpu-network/stop-tour/network-stop-tour-path-recipe';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  DIRECTED_REVERSAL_COSTS,
  FIXED_ENDPOINT_COSTS,
  FIXED_ENDPOINT_ORDER,
  FIXED_ENDPOINT_OPTIMUM,
  TIED_INCUMBENT_COSTS,
  TIED_REVERSAL_COSTS,
  getExhaustiveStopTour,
  getLongReversalFixture,
  getRoundingFixture,
  getStopTourCost
} from './stop-tour-oracle';

function createProps(stopCount: number) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let viewIndex = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length = 1) =>
    createTransientView(graph, `tour-test-${viewIndex++}`, format, length);
  const props: GPUNetworkStopTourProps = {
    id: 'tour',
    matrix: {
      values: view('float32', stopCount * stopCount),
      rowCount: stopCount,
      columnCount: stopCount,
      startsPerRow: 1,
      startNodes: view('uint32', stopCount),
      targetNodes: view('uint32', stopCount),
      direction: 'start-to-target'
    },
    output: {
      stopRows: view('uint32', stopCount),
      sourceStopIds: view('uint32', stopCount),
      stopNodes: view('uint32', stopCount),
      cost: view('float32'),
      validity: view('uint32'),
      status: {
        complete: view('uint32'),
        converged: view('uint32'),
        approximation: view('uint32'),
        iterationCount: view('uint32'),
        iterationLimitReached: view('uint32')
      }
    }
  };
  return {graph, props, view};
}

it('rejects invalid method, stop bounds and budgets with named refusals', () => {
  const {props, view} = createProps(4);
  expect(() => new GPUNetworkStopTour({...props, method: 'unknown' as 'exact'})).toThrow(
    /^tour method must be 'exact' or 'two-opt'/
  );
  for (const stopCount of [1, 13]) {
    expect(() => new GPUNetworkStopTour(createProps(stopCount).props)).toThrow(
      /^tour stopCount \(matrix.rowCount\) must be an integer in \[2, 12\]/
    );
  }
  expect(() => new GPUNetworkStopTour({...createProps(129).props, method: 'two-opt'})).toThrow(
    /^tour stopCount \(matrix.rowCount\) must be an integer in \[2, 128\]/
  );
  expect(() => new GPUNetworkStopTour({...props, maximumIterations: 0})).toThrow(
    /^tour maximumIterations is supported only/
  );
  expect(() => new GPUNetworkStopTour({...props, initialOrder: view('uint32', 4)})).toThrow(
    /^tour initialOrder is supported only/
  );
  for (const maximumIterations of [-1, 17, 1.5]) {
    expect(() => new GPUNetworkStopTour({...props, method: 'two-opt', maximumIterations})).toThrow(
      /^tour maximumIterations must be an integer in \[0, 16\]/
    );
  }
});

it('rejects wrong matrix layouts, malformed destinations and aliased storage', () => {
  const {props, view} = createProps(4);
  const {matrix, output} = props;
  const withMatrix = (overrides: Partial<typeof matrix>) => () =>
    new GPUNetworkStopTour({...props, matrix: {...matrix, ...overrides}});
  const withOutput = (overrides: Partial<typeof output>) => () =>
    new GPUNetworkStopTour({...props, output: {...output, ...overrides}});
  expect(withMatrix({columnCount: 3})).toThrow(
    /^tour matrix.columnCount must equal matrix.rowCount/
  );
  expect(withMatrix({startsPerRow: 2})).toThrow(/^tour matrix.startsPerRow must be 1/);
  expect(withMatrix({startRows: view('uint32', 4)})).toThrow(/^tour matrix.startsPerRow must be 1/);
  expect(withMatrix({direction: 'unknown' as typeof matrix.direction})).toThrow(
    /^tour matrix.direction must be/
  );
  expect(withMatrix({values: view('float32', 15)})).toThrow(
    /^tour matrix.values must have 16 rows/
  );
  expect(withMatrix({targetNodes: undefined})).toThrow(
    /^tour matrix.targetNodes must be a packed uint32 view of 4 rows/
  );
  expect(withMatrix({targetNodes: view('uint32', 3)})).toThrow(
    /^tour matrix.targetNodes must have 4 rows/
  );
  expect(withMatrix({startNodes: view('uint32', 3)})).toThrow(
    /^tour matrix.startNodes must have 4 rows/
  );
  expect(withMatrix({converged: view('uint32', 2)})).toThrow(
    /^tour matrix.converged must have 1 rows/
  );
  expect(withMatrix({iterationLimitReached: view('uint32', 2)})).toThrow(
    /^tour matrix.iterationLimitReached must have 1 rows/
  );
  expect(withMatrix({sourceComplete: view('uint32', 2)})).toThrow(
    /^tour matrix.sourceComplete must have 1 rows/
  );
  expect(withOutput({cost: view('uint32') as unknown as typeof output.cost})).toThrow(
    /^tour output.cost must be packed, uint32-aligned float32 GPU data/
  );
  expect(withOutput({validity: view('uint32', 2)})).toThrow(
    /^tour output.validity must have 1 rows/
  );
  expect(withOutput({status: {...output.status, complete: view('uint32', 2)}})).toThrow(
    /^tour output.status.complete must have 1 rows/
  );
  const unsupportedStatus = {...output.status, overflow: view('uint32')};
  expect(withOutput({status: unsupportedStatus})).toThrow(
    /^tour output.status.overflow has no writer/
  );
  expect(withOutput({stopRows: view('uint32', 3)})).toThrow(
    /^tour output.stopRows must have 4 rows/
  );
  expect(withOutput({stopRows: output.stopNodes})).toThrow(/^tour .*output\./);
  expect(withOutput({stopNodes: matrix.startNodes})).toThrow(
    /^tour outputs must not share buffers with inputs/
  );
  expect(() => new GPUNetworkStopTour({...props, stopIds: view('uint32', 3)})).toThrow(
    /^tour stopIds must have 4 rows/
  );
  expect(
    () => new GPUNetworkStopTour({...props, method: 'two-opt', initialOrder: view('uint32', 3)})
  ).toThrow(/^tour initialOrder must have 4 rows/);
});

it('rejects a tour status destination introduced by a supported getter', () => {
  const {props, view} = createProps(2);
  const {status} = props.output;
  const extra = view('uint32');
  const changingStatus = {
    ...status,
    get complete() {
      Object.defineProperty(this, 'overflow', {value: extra});
      return status.complete;
    }
  };
  expect(
    () => new GPUNetworkStopTour({...props, output: {...props.output, status: changingStatus}})
  ).toThrow(/^tour output.status.overflow was added or removed while output.status was being read/);
});

it('refuses to overwrite the matrix cutoff, including a distinct view of its allocation', () => {
  const {graph, props, view} = createProps(2);
  const allocation = view('float32', 2);
  const cutoff = graph.createDataView(allocation.buffer, {format: 'float32', length: 1});
  const adjacent = graph.createDataView(allocation.buffer, {
    format: 'float32',
    length: 1,
    byteOffset: 4
  });
  for (const cost of [cutoff, adjacent]) {
    expect(
      () =>
        new GPUNetworkStopTour({
          ...props,
          matrix: {...props.matrix, costLimit: cutoff},
          output: {...props.output, cost}
        })
    ).toThrow(
      /^tour outputs must not share buffers with inputs: output.cost conflicts with matrix.costLimit/
    );
  }
});

it('snapshots nested views and declares bounded subset and gated reversal nodes', () => {
  const {graph, props, view} = createProps(12);
  const originalRows = props.output.stopRows;
  const tour = new GPUNetworkStopTour(props);
  props.matrix.rowCount = 2;
  props.output.stopRows = view('uint32', 2);
  const exactNodes = tour.getCommandNodes(graph);
  expect(tour.props.output.stopRows).toBe(originalRows);
  expect(exactNodes).toHaveLength(tour.estimatedCommandNodeCount);
  expect(exactNodes.filter(node => node.id.startsWith('tour-subset-'))).toHaveLength(11);
  const exactKernels = getParsedKernelSources(exactNodes).configurations;
  expect(exactKernels.some(({source}) => source.includes('countOneBits(remaining)'))).toBe(true);

  const large = createProps(128);
  const heuristic = new GPUNetworkStopTour({
    ...large.props,
    method: 'two-opt',
    maximumIterations: 16,
    initialOrder: large.view('uint32', 128),
    stopIds: large.view('uint32', 128),
    matrix: {
      ...large.props.matrix,
      converged: large.view('uint32'),
      iterationLimitReached: large.view('uint32'),
      sourceComplete: large.view('uint32')
    }
  });
  const heuristicNodes = heuristic.getCommandNodes(large.graph);
  expect(heuristicNodes).toHaveLength(heuristic.estimatedCommandNodeCount);
  expect(heuristicNodes[0].id).toBe('tour-read-matrix-limit');
  expect(heuristicNodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(80);
  const heuristicKernels = getParsedKernelSources(heuristicNodes).configurations;
  expect(
    heuristicKernels.some(({source}) => source.includes('getArcBits(previousStop, nextStop)'))
  ).toBe(true);
  for (const kernels of [exactKernels, heuristicKernels]) {
    const arcCalls = kernels.filter(({source}) => source.includes('addArcCost(&'));
    expect(arcCalls.length).toBeGreaterThan(0);
    for (const {source} of arcCalls) {
      expect(source).toContain('addArcCost(&sum, arc)');
      expect(source).not.toMatch(/addArcCost\(\s*&\s*\w+\s*(?:\.|\[)/);
    }
  }
});

it('rejects a leg index outside the tour before declaring its path', () => {
  const {graph, props, view} = createProps(4);
  expect(() =>
    addNetworkStopTourLegPathRecipe(graph, {
      id: 'leg',
      tour: props.output,
      legIndex: 3,
      topology: {
        offsets: view('uint32', 5),
        neighbors: view('uint32', 3),
        weights: view('float32', 3)
      },
      output: {ids: view('uint32', 4), status: {count: view('uint32'), overflow: view('uint32')}}
    })
  ).toThrow(/^leg legIndex must be an integer in \[0, 2\]/);
});

it('protects all recipe input buffers from path destinations', () => {
  const {graph, props, view} = createProps(2);
  const topology = {
    offsets: view('uint32', 4),
    neighbors: view('uint32', 2),
    weights: view('float32', 2)
  };
  const costLimit = view('float32');
  const nodeIds = view('uint32', 3);
  const output = {
    ids: view('uint32', 2),
    status: {count: view('uint32'), overflow: view('uint32')}
  };
  const leg = {
    id: 'leg',
    tour: props.output,
    legIndex: 0,
    topology,
    nodeIds,
    matrix: {direction: 'start-to-target' as const, costLimit}
  };
  for (const [destinations, message] of [
    [{...output, ids: topology.neighbors}, 'output.ids conflicts with topology.neighbors'],
    [
      {...output, nodeRows: props.output.stopNodes},
      'output.nodeRows conflicts with tour.stopNodes'
    ],
    [
      {...output, status: {...output.status, count: props.output.validity}},
      'output.status.count conflicts with tour.validity'
    ],
    [{...output, pathCosts: costLimit}, 'output.pathCosts conflicts with matrix.costLimit'],
    [{...output, ids: nodeIds}, 'output.ids conflicts with nodeIds']
  ] as const) {
    expect(() => addNetworkStopTourLegPathRecipe(graph, {...leg, output: destinations})).toThrow(
      `leg outputs must not share buffers with inputs: ${message}`
    );
  }
});

it('rejects ordinary and getter-added unwritten leg status destinations before commit', () => {
  const {graph, props, view} = createProps(2);
  const status = {count: view('uint32'), overflow: view('uint32')};
  const complete = view('uint32');
  const leg = {
    id: 'leg',
    tour: props.output,
    legIndex: 0,
    topology: {
      offsets: view('uint32', 4),
      neighbors: view('uint32', 2),
      weights: view('float32', 2)
    },
    output: {ids: view('uint32', 3), status}
  };
  const extra = {...status, complete};
  expect(() =>
    addNetworkStopTourLegPathRecipe(graph, {...leg, output: {...leg.output, status: extra}})
  ).toThrow(/^leg output.status.complete has no writer/);
  const changingStatus = {
    ...status,
    get count() {
      Object.defineProperty(this, 'complete', {value: complete});
      return status.count;
    }
  };
  expect(() =>
    addNetworkStopTourLegPathRecipe(graph, {
      ...leg,
      output: {...leg.output, status: changingStatus}
    })
  ).toThrow(/^leg output.status.complete was added or removed while output.status was being read/);
  expect(() => addNetworkStopTourLegPathRecipe(graph, leg)).not.toThrow();
});

it('allows a corrected same-ID retry and connects both stages to the tour validity view', () => {
  const {graph, props, view} = createProps(2);
  const costLimit = view('float32');
  const leg = {
    id: 'leg',
    tour: props.output,
    legIndex: 0,
    topology: {
      offsets: view('uint32', 4),
      neighbors: view('uint32', 2),
      weights: view('float32', 2)
    },
    matrix: {direction: 'start-to-target' as const, costLimit},
    output: {ids: view('uint32', 3), status: {count: view('uint32'), overflow: view('uint32')}}
  };
  expect(() => addNetworkStopTourLegPathRecipe(graph, {...leg, maximumPathLength: 0})).toThrow(
    /^leg-extract maximumPathLength must be an integer in \[1, 65536\]/
  );
  const result = addNetworkStopTourLegPathRecipe(graph, {...leg, maximumPathLength: 6});
  const [search, extraction] = result.contributors;
  if (
    !(search instanceof GPUNetworkReachability) ||
    !(extraction instanceof GPUNetworkPathExtraction)
  ) {
    throw new Error('Expected reachability and path-extraction stages for the forward leg');
  }
  expect(search.props.startCount).toBe(leg.tour.validity);
  expect(search.props.costLimit).toBe(costLimit);
  expect(extraction.props.targetCount).toBe(leg.tour.validity);
  expect(result.outputs.path.ids).toBe(leg.output.ids);
});

function makeCPUInput(costs: number[], stopCount: number) {
  const startNodes = Uint32Array.from({length: stopCount}, (_, row) => 30 + row * 2);
  return {costs: Float32Array.from(costs), startNodes, targetNodes: new Uint32Array(startNodes)};
}

function createOperationProps(): NetworkStopTourOperationProps {
  return {
    id: 'host-tour',
    stopCount: 2,
    costs: 'costs',
    startNodes: 'nodes',
    targetNodes: 'nodes',
    output: {
      stopRows: 'out-rows',
      stopNodes: 'out-nodes',
      sourceStopIds: 'out-ids',
      cost: 'out-cost',
      validity: 'out-validity',
      status: {
        complete: 'out-complete',
        converged: 'out-converged',
        iterationCount: 'out-iterations',
        iterationLimitReached: 'out-limit',
        approximation: 'out-approximation'
      }
    }
  };
}

it('rejects ordinary and getter-added unwritten status names in both graph operations', () => {
  for (const Operation of [GPUNetworkStopTourOperation, CPUNetworkStopTourOperation]) {
    const props = createOperationProps();
    const {status} = props.output;
    const extra = {...status, overflow: 'extra-overflow'};
    expect(() => new Operation({...props, output: {...props.output, status: extra}})).toThrow(
      /^host-tour output.status.overflow has no writer/
    );
    const changingStatus = {
      ...status,
      get complete() {
        Object.defineProperty(this, 'overflow', {value: 'extra-overflow'});
        return status.complete;
      }
    };
    expect(
      () => new Operation({...props, output: {...props.output, status: changingStatus}})
    ).toThrow(
      /^host-tour output.status.overflow was added or removed while output.status was being read/
    );
  }
});

it('suppresses CPU scoring when only the matrix limit flag signals incomplete input', () => {
  for (const method of ['exact', 'two-opt'] as const) {
    const input = makeCPUInput([0, 6, Infinity, 0], 2);
    const stopped = computeNetworkStopTourOnCPU(
      {...input, matrixIterationLimitReached: Uint32Array.of(1)},
      {method}
    );
    expect(stopped.validity[0]).toBe(0);
    expect(stopped.status.complete[0]).toBe(0);
    expect(stopped.status.converged[0]).toBe(0);
    expect(stopped.status.iterationLimitReached[0]).toBe(0);
    expect(stopped.status.iterationCount[0]).toBe(0);
    expect(
      computeNetworkStopTourOnCPU(
        {...input, matrixIterationLimitReached: Uint32Array.of(0)},
        {method}
      ).cost[0]
    ).toBe(6);
  }
});

it('matches exhaustive enumeration and the hand-proven optimum', () => {
  const fixture = makeCPUInput(FIXED_ENDPOINT_COSTS, 5);
  const sourceIds = Uint32Array.of(801, 7, 303, 85, 19);
  const actual = computeNetworkStopTourOnCPU({...fixture, stopIds: sourceIds});
  expect(getExhaustiveStopTour(FIXED_ENDPOINT_COSTS, 5)).toEqual({
    order: FIXED_ENDPOINT_ORDER,
    cost: FIXED_ENDPOINT_OPTIMUM
  });
  expect(Array.from(actual.stopRows)).toEqual(FIXED_ENDPOINT_ORDER);
  expect(Array.from(actual.stopNodes)).toEqual([30, 34, 32, 36, 38]);
  expect(Array.from(actual.sourceStopIds)).toEqual([801, 303, 7, 85, 19]);
  expect(actual.cost[0]).toBe(FIXED_ENDPOINT_OPTIMUM);
  expect(actual.validity[0]).toBe(1);
  expect(actual.status.complete[0]).toBe(1);
});

it('matches exhaustive ties and sparse directed routes, including exact infeasibility', () => {
  for (const [stopCount, costs] of [
    [2, [0, 0, Infinity, 0]],
    [4, [0, 1, 1, Infinity, Infinity, 0, 2, 1, Infinity, 2, 0, 1, Infinity, Infinity, Infinity, 0]],
    [4, [0, Infinity, 1, 9, NaN, 0, -1, 3, Infinity, 2, 0, 9, Infinity, 2, 3, 0]],
    [3, [0, Infinity, 1, Infinity, 0, 2, Infinity, 2, 0]]
  ] as const) {
    const expected = getExhaustiveStopTour(costs, stopCount);
    const actual = computeNetworkStopTourOnCPU(makeCPUInput([...costs], stopCount));
    expect(actual.cost[0]).toBe(expected.cost);
    expect([...actual.stopRows]).toEqual(
      expected.order.length ? expected.order : Array(stopCount).fill(0xffffffff)
    );
    expect(actual.validity[0]).toBe(Number(expected.order.length > 0));
    expect(actual.status.complete[0]).toBe(1);
  }
});

it('scores internal reverse arcs, rejects equal moves and uses a stable reversal tie order', () => {
  const harmful = makeCPUInput(DIRECTED_REVERSAL_COSTS, 4);
  expect(getStopTourCost(harmful.costs, 4, [0, 2, 1, 3])).toBe(32);
  const unchanged = computeNetworkStopTourOnCPU(harmful, {method: 'two-opt'});
  expect([...unchanged.stopRows]).toEqual([0, 1, 2, 3]);
  expect(unchanged.cost[0]).toBe(19);
  expect(unchanged.status.iterationCount[0]).toBe(1);
  expect(unchanged.status.converged[0]).toBe(1);

  const tied = makeCPUInput(TIED_REVERSAL_COSTS, 5);
  const improved = computeNetworkStopTourOnCPU(tied, {method: 'two-opt', maximumIterations: 1});
  expect([...improved.stopRows]).toEqual([0, 2, 1, 3, 4]);
  expect(improved.cost[0]).toBe(10);
  expect(improved.status.iterationLimitReached[0]).toBe(1);
  const alreadyBest = computeNetworkStopTourOnCPU(
    {
      ...makeCPUInput(TIED_INCUMBENT_COSTS, 4),
      initialOrder: Uint32Array.of(0, 2, 1, 3)
    },
    {method: 'two-opt'}
  );
  expect([...alreadyBest.stopRows]).toEqual([0, 2, 1, 3]);
  expect(alreadyBest.cost[0]).toBe(3);
  expect(alreadyBest.status.converged[0]).toBe(1);
  expect(alreadyBest.status.iterationCount[0]).toBe(1);
});

it('repairs a sparse seed with one feasible reversal and honours a zero budget', () => {
  const fixture = getLongReversalFixture();
  const input = makeCPUInput(fixture.costs, fixture.stopCount);
  const improved = computeNetworkStopTourOnCPU(input, {method: 'two-opt'});
  expect([...improved.stopRows]).toEqual(fixture.order);
  expect(improved.cost[0]).toBe(fixture.cost);
  expect(improved.cost[0]).toBe(153);
  expect(improved.status.iterationCount[0]).toBe(2);
  const stopped = computeNetworkStopTourOnCPU(input, {method: 'two-opt', maximumIterations: 0});
  expect(stopped.cost[0]).toBe(Infinity);
  expect(stopped.status.iterationCount[0]).toBe(0);
  expect(stopped.status.iterationLimitReached[0]).toBe(1);
});

it('allows CPU callers beyond the GPU grid and pass caps and enforces the CPU exact bound', () => {
  const result = computeNetworkStopTourOnCPU(makeCPUInput([0, 6, Infinity, 0], 2), {
    method: 'two-opt',
    maximumIterations: 17
  });
  expect(result.cost[0]).toBe(6);
  expect(result.status.iterationCount[0]).toBe(1);
  expect(result.status.converged[0]).toBe(1);
  const props: NetworkStopTourOperationProps = {
    ...createOperationProps(),
    method: 'two-opt',
    maximumIterations: 17
  };
  expect(() => new CPUNetworkStopTourOperation(props)).not.toThrow();
  expect(() => new GPUNetworkStopTourOperation(props)).toThrow(
    /^host-tour maximumIterations must be an integer in \[0, 16\]/
  );
  const largeProps = {...props, stopCount: 129, maximumIterations: 0};
  expect(() => new CPUNetworkStopTourOperation(largeProps)).not.toThrow();
  expect(() => new GPUNetworkStopTourOperation(largeProps)).toThrow(
    /^host-tour stopCount \(matrix.rowCount\) must be an integer in \[2, 128\]/
  );

  const pathCount = 13;
  const sparseMatrix = Array<number>(pathCount * pathCount).fill(Infinity);
  for (let row = 0; row < pathCount - 1; row++) sparseMatrix[row * pathCount + row + 1] = 1;
  expect(computeNetworkStopTourOnCPU(makeCPUInput(sparseMatrix, pathCount)).cost[0]).toBe(12);
  const exactTooLarge = {
    ...props,
    method: 'exact' as const,
    stopCount: 17,
    maximumIterations: undefined
  };
  expect(() => new CPUNetworkStopTourOperation(exactTooLarge)).toThrow(
    /^host-tour stopCount \(matrix.rowCount\) must be an integer in \[2, 16\]/
  );
  expect(() =>
    computeNetworkStopTourOnCPU(makeCPUInput(Array(17 * 17).fill(Infinity), 17))
  ).toThrow(
    /^computeNetworkStopTourOnCPU stopCount \(matrix.rowCount\) must be an integer in \[2, 16\]/
  );
});

it('preserves exact binary32 sum order across subnormals, midpoint rounding and overflow', () => {
  const result = computeNetworkStopTourOnCPU(makeCPUInput(getRoundingFixture(), 4));
  expect([...result.stopRows]).toEqual([0, 2, 1, 3]);
  expect(result.cost[0]).toBe(2 ** 24);
  const roundedUp = computeNetworkStopTourOnCPU(
    {
      ...makeCPUInput(getRoundingFixture(), 4),
      initialOrder: Uint32Array.of(0, 1, 2, 3)
    },
    {method: 'two-opt', maximumIterations: 0}
  );
  expect(roundedUp.cost[0]).toBe(2 ** 24 + 2);
  const largestFloat = (2 - 2 ** -23) * 2 ** 127;
  const overflow = computeNetworkStopTourOnCPU(
    makeCPUInput([0, largestFloat, 0, 0, 0, largestFloat, 0, 0, 0], 3)
  );
  expect(overflow.cost[0]).toBe(Infinity);
  expect(overflow.validity[0]).toBe(1);
});
