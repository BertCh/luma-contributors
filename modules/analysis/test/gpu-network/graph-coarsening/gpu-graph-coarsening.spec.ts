// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUGraphCoarsening,
  type GPUGraphCoarseningOutput
} from '../../../src/gpu-network/graph-coarsening/index';
import {
  decodeGPUNetworkStatisticsWords,
  getGPUNetworkStatisticsLength,
  GPUNetworkStatistics
} from '../../../src/gpu-network/network-statistics/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOptimizationHarness} from '../network-optimization/optimization-test-harness';
import {createCoarseningOutput} from './graph-coarsening-fixture';
import {
  buildCoarseningTopology,
  computeCoarseningReference,
  computeDirectedDistances,
  DIRECTED_ARCS,
  HIERARCHY_ARCS,
  HIERARCHY_MASSES,
  MAXIMALITY_ARCS,
  ROUNDING_ARCS,
  TIE_ARCS,
  undirectedArcs,
  type CoarseningArc,
  type CoarseningReferenceLevel
} from './graph-coarsening-reference';

type ReadView = (view: GraphDataView) => number[];

function expectStatus(
  read: ReadView,
  output: GPUGraphCoarseningOutput,
  expected: {
    count: number;
    iterationCount: number;
    converged: boolean;
    iterationLimitReached: boolean;
    candidateOverflow?: boolean;
    invalidCount: number;
  }
) {
  const {status} = output;
  expect(read(status.count)).toEqual([expected.count]);
  expect(read(status.iterationCount)).toEqual([expected.iterationCount]);
  expect(read(status.converged)).toEqual([Number(expected.converged)]);
  expect(read(status.iterationLimitReached)).toEqual([Number(expected.iterationLimitReached)]);
  expect(read(status.candidateOverflow)).toEqual([Number(expected.candidateOverflow ?? false)]);
  expect(read(status.invalidCount)).toEqual([expected.invalidCount]);
  expect(read(status.complete)).toEqual([Number(expected.converged)]);
}

function expectHierarchy(
  read: ReadView,
  output: GPUGraphCoarseningOutput,
  levels: readonly CoarseningReferenceLevel[],
  nodeCount: number,
  originalArcs: readonly CoarseningArc[]
) {
  const originalDistances = computeDirectedDistances(nodeCount, originalArcs);
  for (const [levelIndex, ports] of output.levels.entries()) {
    const reference = levels[levelIndex];
    const expectedNodes = reference?.nodeWeights.length ?? 0;
    const expectedEdges = reference?.neighbors.length ?? 0;
    expect(read(ports.nodeCount)).toEqual([expectedNodes]);
    expect(read(ports.edgeCount)).toEqual([expectedEdges]);
    if (!reference) continue;
    const offsets = read(ports.topology.offsets);
    expect(offsets).toEqual([
      ...reference.offsets,
      ...Array(nodeCount - expectedNodes).fill(expectedEdges)
    ]);
    const mapping = reference.fineToCoarse;
    expect(read(ports.fineToCoarse)).toEqual([
      ...mapping,
      ...Array(nodeCount - mapping.length).fill(0xffffffff)
    ]);
    expect(read(ports.nodeMask)).toEqual([
      ...Array(expectedNodes).fill(1),
      ...Array(nodeCount - expectedNodes).fill(0)
    ]);

    const neighbors = read(ports.topology.neighbors).slice(0, expectedEdges);
    const minimum = read(ports.edgeMinimum).slice(0, expectedEdges);
    const maximum = read(ports.edgeMaximum).slice(0, expectedEdges);
    const diameter = read(ports.diameterUpperBound).slice(0, expectedNodes);
    expect(neighbors).toEqual(reference.neighbors);
    expect(read(ports.topology.weights).slice(0, expectedEdges)).toEqual(reference.weights);
    expect(read(ports.nodeWeights).slice(0, expectedNodes)).toEqual(reference.nodeWeights);
    expect(minimum).toEqual(reference.edgeMinimum);
    expect(maximum).toEqual(reference.edgeMaximum);
    for (const [node, value] of diameter.entries()) {
      expect(Number.isFinite(value)).toBe(true);
      expect(value).toBeGreaterThanOrEqual(reference.diameterUpperBound[node]);
      // A merge performs at most two outward additions. Each adds at most 1.5 ULPs of its
      // sum. On nonnegative operands the relative errors compound with depth; eight ULPs
      // of the final value per level cover that growth over this hierarchy budget.
      const ulp = value > 0 ? 2 ** (Math.floor(Math.log2(value)) - 23) : 2 ** -149;
      expect(value - reference.diameterUpperBound[node]).toBeLessThanOrEqual(
        8 * (levelIndex + 1) * ulp
      );
    }

    const lowerArcs: CoarseningArc[] = [];
    const upperArcs: CoarseningArc[] = [];
    for (let source = 0; source < expectedNodes; source++) {
      for (let slot = offsets[source]; slot < offsets[source + 1]; slot++) {
        const destination = neighbors[slot];
        lowerArcs.push([source, destination, minimum[slot]]);
        upperArcs.push([source, destination, maximum[slot] + diameter[destination]]);
      }
    }
    const lowerDistances = computeDirectedDistances(expectedNodes, lowerArcs);
    const upperDistances = computeDirectedDistances(expectedNodes, upperArcs);
    for (let source = 0; source < nodeCount; source++) {
      for (let destination = 0; destination < nodeCount; destination++) {
        const sourceGroup = reference.originalToCoarse[source];
        const destinationGroup = reference.originalToCoarse[destination];
        const originalCost = originalDistances[source][destination];
        const lower = lowerDistances[sourceGroup][destinationGroup];
        const upper = diameter[sourceGroup] + upperDistances[sourceGroup][destinationGroup];
        if (Number.isFinite(originalCost)) {
          expect(Number.isFinite(lower) && Number.isFinite(upper)).toBe(true);
          expect(lower).toBeLessThanOrEqual(originalCost);
          expect(upper).toBeGreaterThanOrEqual(originalCost);
        } else {
          expect(lower).toBe(Infinity);
          expect(upper).toBe(Infinity);
        }
      }
    }
  }
}

it('matches a three-level oracle, resets scalar counts and skips inactive array writes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const nodeCount = HIERARCHY_MASSES.length;
  const input = buildCoarseningTopology(nodeCount, HIERARCHY_ARCS, true);
  const offsets = harness.input('uint32', input.offsets);
  const weights = harness.input('float32', input.weights);
  const masses = Float32Array.from(HIERARCHY_MASSES);
  const nodeWeights = harness.input('float32', masses);
  const target = harness.input('uint32', Uint32Array.of(2));
  const output = createCoarseningOutput(harness.output, nodeCount, input.neighbors.length, 4);
  const contributor = new GPUGraphCoarsening({
    topology: {offsets, neighbors: harness.input('uint32', input.neighbors), weights},
    targetNodeCount: target,
    nodeWeights,
    maximumIterations: 4,
    maximumMatchingIterations: 3,
    output
  });
  const compare = (read: ReadView, targetNodeCount: number) => {
    const expected = computeCoarseningReference(
      HIERARCHY_MASSES,
      HIERARCHY_ARCS,
      targetNodeCount,
      4
    );
    expectStatus(read, output, {...expected, count: expected.levels.length, invalidCount: 0});
    expectHierarchy(read, output, expected.levels, nodeCount, HIERARCHY_ARCS);
  };
  const badOffsets = input.offsets.slice();
  badOffsets[0] = 1;
  const badWeights = input.weights.slice();
  badWeights[0] = -1;
  const inactiveLevel = output.levels[2];
  const inactiveViews = [
    inactiveLevel.topology.offsets,
    inactiveLevel.fineToCoarse,
    inactiveLevel.nodeMask
  ];
  let previouslyPublishedArrays: number[][] = [];
  const read = await harness.run(
    contributor,
    (read, encoding) => {
      if (encoding === 0) {
        compare(read, 2);
        previouslyPublishedArrays = inactiveViews.map(view => read(view).slice());
        harness.rewrite(target, Uint32Array.of(6));
      } else if (encoding === 1) {
        compare(read, 6);
        expect(inactiveViews.map(read)).toEqual(previouslyPublishedArrays);
        harness.rewrite(offsets, badOffsets);
        harness.rewrite(weights, badWeights);
        harness.rewrite(nodeWeights, Float32Array.of(Infinity, ...masses.slice(1)));
        harness.rewrite(target, Uint32Array.of(0));
      } else {
        expectStatus(read, output, {
          count: 0,
          iterationCount: 0,
          converged: false,
          iterationLimitReached: false,
          invalidCount: 4
        });
        expectHierarchy(read, output, [], nodeCount, HIERARCHY_ARCS);
        expect(inactiveViews.map(read)).toEqual(previouslyPublishedArrays);
        harness.rewrite(offsets, input.offsets);
        harness.rewrite(weights, input.weights);
        harness.rewrite(nodeWeights, masses);
        harness.rewrite(target, Uint32Array.of(2));
      }
    },
    4
  );
  compare(read, 2);
});

for (const {name, arcs, nodeCount, targetNodeCount, maximumIterations, weighted} of [
  {
    name: 'target clipping with unweighted ties',
    arcs: TIE_ARCS,
    nodeCount: 6,
    targetNodeCount: 5,
    maximumIterations: 2,
    weighted: false
  },
  {
    name: 'directed reachability and a stalled round',
    arcs: DIRECTED_ARCS,
    nodeCount: 4,
    targetNodeCount: 1,
    maximumIterations: 3,
    weighted: true
  },
  {
    name: 'a partial hierarchy at the budget limit',
    arcs: HIERARCHY_ARCS,
    nodeCount: 7,
    targetNodeCount: 2,
    maximumIterations: 1,
    weighted: true
  },
  {
    name: 'zero budget',
    arcs: HIERARCHY_ARCS,
    nodeCount: 7,
    targetNodeCount: 2,
    maximumIterations: 0,
    weighted: true
  },
  {
    name: 'an already reached target',
    arcs: HIERARCHY_ARCS,
    nodeCount: 7,
    targetNodeCount: 7,
    maximumIterations: 2,
    weighted: true
  },
  {
    name: 'zero-weight reciprocal edges',
    arcs: [
      [1, 2, 0],
      [2, 1, 0]
    ] as const,
    nodeCount: 3,
    targetNodeCount: 2,
    maximumIterations: 2,
    weighted: true
  },
  {
    name: 'an empty live network in allocated CSR',
    arcs: [] as CoarseningArc[],
    nodeCount: 3,
    targetNodeCount: 1,
    maximumIterations: 2,
    weighted: false
  }
]) {
  it(`matches the CPU oracle for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createOptimizationHarness(device);
    const effectiveArcs = weighted
      ? arcs
      : arcs.map(([source, destination]) => [source, destination, 1] as const);
    const input = buildCoarseningTopology(nodeCount, effectiveArcs, true);
    const output = createCoarseningOutput(
      harness.output,
      nodeCount,
      input.neighbors.length,
      maximumIterations
    );
    const read = await harness.run(
      new GPUGraphCoarsening({
        topology: {
          offsets: harness.input('uint32', input.offsets),
          neighbors: harness.input('uint32', input.neighbors),
          weights: weighted ? harness.input('float32', input.weights) : undefined
        },
        targetNodeCount,
        maximumIterations,
        maximumMatchingIterations: 3,
        output
      })
    );
    const reference = computeCoarseningReference(
      Array(nodeCount).fill(1),
      effectiveArcs,
      targetNodeCount,
      maximumIterations
    );
    expectStatus(read, output, {...reference, count: reference.levels.length, invalidCount: 0});
    expectHierarchy(read, output, reference.levels, nodeCount, effectiveArcs);
  });
}

it('stalls cleanly with zero allocated edge slots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const output = createCoarseningOutput(harness.output, 3, 0, 2);
  const read = await harness.run(
    new GPUGraphCoarsening({
      topology: {
        offsets: harness.input('uint32', Uint32Array.of(0, 0, 0, 0)),
        neighbors: harness.output('uint32', 0)
      },
      targetNodeCount: 1,
      maximumIterations: 2,
      maximumMatchingIterations: 2,
      output
    })
  );
  expectStatus(read, output, {
    count: 0,
    iterationCount: 1,
    converged: false,
    iterationLimitReached: false,
    invalidCount: 0
  });
  expectHierarchy(read, output, [], 3, []);
});

for (const testCase of [
  {
    name: 'completes a maximal matching within one contraction level',
    arcs: MAXIMALITY_ARCS,
    nodeCount: 4,
    targetNodeCount: 2,
    maximumIterations: 1,
    maximumMatchingIterations: 2,
    expectedMapping: [0, 0, 1, 1]
  },
  {
    name: 'withholds a nonmaximal level when the matching budget expires',
    arcs: MAXIMALITY_ARCS,
    nodeCount: 4,
    targetNodeCount: 2,
    maximumIterations: 1,
    maximumMatchingIterations: 1
  },
  {
    name: 'selects the smaller neighbor when the two tied proposals can affect publication',
    arcs: TIE_ARCS,
    nodeCount: 6,
    targetNodeCount: 4,
    maximumIterations: 1,
    maximumMatchingIterations: 1,
    expectedMapping: [0, 1, 2, 1, 0, 3]
  },
  {
    name: 'bounds the endpoint distance lost by ordinary float32 addition',
    arcs: ROUNDING_ARCS,
    nodeCount: 4,
    targetNodeCount: 1,
    maximumIterations: 2,
    maximumMatchingIterations: 2,
    expectedMapping: [0, 0, 1, 1],
    endpointDistance: 2 + 2 ** -24
  }
]) {
  it(testCase.name, async () => {
    const {
      arcs,
      nodeCount,
      targetNodeCount,
      maximumIterations,
      maximumMatchingIterations,
      expectedMapping,
      endpointDistance
    } = testCase;
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createOptimizationHarness(device);
    const input = buildCoarseningTopology(nodeCount, arcs);
    const output = createCoarseningOutput(
      harness.output,
      nodeCount,
      input.neighbors.length,
      maximumIterations
    );
    const read = await harness.run(
      new GPUGraphCoarsening({
        topology: {
          offsets: harness.input('uint32', input.offsets),
          neighbors: harness.input('uint32', input.neighbors),
          weights: harness.input('float32', input.weights)
        },
        targetNodeCount,
        maximumIterations,
        maximumMatchingIterations,
        output
      })
    );
    const expected = computeCoarseningReference(
      Array(nodeCount).fill(1),
      arcs,
      targetNodeCount,
      maximumIterations,
      maximumMatchingIterations
    );
    expectStatus(read, output, {...expected, count: expected.levels.length, invalidCount: 0});
    expectHierarchy(read, output, expected.levels, nodeCount, arcs);
    if (expectedMapping) expect(read(output.levels[0].fineToCoarse)).toEqual(expectedMapping);
    if (endpointDistance !== undefined) {
      expect(read(output.levels[1].diameterUpperBound)[0]).toBeGreaterThanOrEqual(endpointDistance);
    }
  });
}

it('composes a published two-to-one level with network statistics on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  // A spare arc slot keeps the CSR usable by mask-aware consumers requiring allocated slots.
  const output = createCoarseningOutput(harness.output, 2, 3, 1);
  const producer = new GPUGraphCoarsening({
    topology: {
      offsets: harness.input('uint32', Uint32Array.of(0, 1, 2)),
      neighbors: harness.input('uint32', Uint32Array.of(1, 0, 0xffffffff))
    },
    targetNodeCount: 1,
    maximumIterations: 1,
    maximumMatchingIterations: 1,
    output
  });
  const level = output.levels[0];
  const statisticsOutput = harness.output('uint32', getGPUNetworkStatisticsLength());
  const statistics = new GPUNetworkStatistics({
    topology: level.topology,
    nodeMask: level.nodeMask,
    maximumComponentIterations: 2,
    output: statisticsOutput
  });
  const read = await harness.run({
    getCommandNodes: graph => [
      ...producer.getCommandNodes(graph),
      ...statistics.getCommandNodes(graph)
    ]
  });
  expect(read(level.nodeCount)).toEqual([1]);
  expect(read(level.nodeMask)).toEqual([1, 0]);
  expect(decodeGPUNetworkStatisticsWords(read(statisticsOutput))).toMatchObject({
    liveNodeCount: 1,
    componentCount: 1,
    isolatedNodeCount: 1,
    largestComponentSize: 1,
    liveEdgeCount: 0
  });
});

it('keeps an exactly representable crossing weight when a huge self-loop becomes live', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const offsets = harness.input('uint32', Uint32Array.of(0, 1, 3, 3));
  const neighbors = harness.input('uint32', Uint32Array.of(1, 0, 2, 0));
  const weights = harness.input('float32', Float32Array.of(4, 4, 1, 2 ** 65));
  const output = createCoarseningOutput(harness.output, 3, 4, 1);
  const assertCrossing = (read: ReadView) => {
    const level = output.levels[0];
    expect(read(level.edgeCount)).toEqual([1]);
    expect(read(level.topology.offsets)).toEqual([0, 1, 1, 1]);
    expect(read(level.topology.neighbors)[0]).toBe(1);
    expect(read(level.topology.weights)[0]).toBe(1);
    expect(read(level.edgeMinimum)[0]).toBe(1);
    expect(read(level.edgeMaximum)[0]).toBe(1);
  };
  const read = await harness.run(
    new GPUGraphCoarsening({
      topology: {offsets, neighbors, weights},
      targetNodeCount: 2,
      maximumIterations: 1,
      maximumMatchingIterations: 1,
      output
    }),
    read => {
      assertCrossing(read);
      harness.rewrite(offsets, Uint32Array.of(0, 2, 4, 4));
      harness.rewrite(neighbors, Uint32Array.of(1, 0, 0, 2));
      harness.rewrite(weights, Float32Array.of(4, 2 ** 65, 4, 1));
    }
  );
  assertCrossing(read);
});

it('ranks across two scan workgroups and contracts through the radix sort route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const nodeCount = 260;
  const edges = Array.from(
    {length: nodeCount - 1},
    (_, index) => [index, index + 1, index % 2 === 0 ? 9 : 1] as const
  );
  const arcs = undirectedArcs(edges);
  const input = buildCoarseningTopology(nodeCount, arcs);
  const output = createCoarseningOutput(harness.output, nodeCount, input.neighbors.length, 1);
  const read = await harness.run(
    new GPUGraphCoarsening({
      topology: {
        offsets: harness.input('uint32', input.offsets),
        neighbors: harness.input('uint32', input.neighbors),
        weights: harness.input('float32', input.weights)
      },
      targetNodeCount: 131,
      maximumIterations: 1,
      maximumMatchingIterations: 1,
      output
    })
  );
  const level = output.levels[0];
  expectStatus(read, output, {
    count: 1,
    iterationCount: 1,
    converged: true,
    iterationLimitReached: false,
    invalidCount: 0
  });
  expect(read(level.nodeCount)).toEqual([131]);
  expect(read(level.edgeCount)).toEqual([260]);
  expect(read(level.fineToCoarse)).toEqual([
    ...Array.from({length: 258}, (_, index) => Math.floor(index / 2)),
    129,
    130
  ]);
  expect(read(level.topology.offsets).slice(127, 132)).toEqual([253, 255, 257, 259, 260]);
  expect(read(level.topology.neighbors).slice(255, 260)).toEqual([127, 129, 128, 130, 129]);
  expect(read(level.topology.weights).slice(255, 260)).toEqual([1, 1, 1, 9, 9]);
});

for (const startsOverLimit of [true, false]) {
  it(`reports a CSR row above 256 slots on the ${startsOverLimit ? 'initial' : 'contracted'} graph`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createOptimizationHarness(device);
    const arcs = undirectedArcs([
      [0, 1, 9],
      ...Array.from(
        {length: 257},
        (_, index) => [startsOverLimit || index < 128 ? 0 : 1, index + 2, 1] as const
      )
    ]);
    const nodeCount = 259;
    const input = buildCoarseningTopology(nodeCount, arcs);
    const output = createCoarseningOutput(harness.output, nodeCount, input.neighbors.length, 2);
    const read = await harness.run(
      new GPUGraphCoarsening({
        topology: {
          offsets: harness.input('uint32', input.offsets),
          neighbors: harness.input('uint32', input.neighbors),
          weights: harness.input('float32', input.weights)
        },
        targetNodeCount: 1,
        maximumIterations: 2,
        maximumMatchingIterations: 1,
        output
      })
    );
    const expectedCount = startsOverLimit ? 0 : 1;
    expectStatus(read, output, {
      count: expectedCount,
      iterationCount: expectedCount,
      converged: false,
      iterationLimitReached: false,
      candidateOverflow: true,
      invalidCount: 0
    });
    expect(read(output.levels[1].nodeCount)).toEqual([0]);
    expect(read(output.levels[1].edgeCount)).toEqual([0]);
    if (!startsOverLimit) {
      expect(read(output.levels[0].nodeCount)).toEqual([258]);
      expect(read(output.levels[0].topology.offsets).slice(0, 2)).toEqual([0, 257]);
    }
  });
}
