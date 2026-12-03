// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUGraphCoarsening,
  type GPUGraphCoarseningProps
} from '../../../src/gpu-network/graph-coarsening/index';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createCoarseningOutput} from './graph-coarsening-fixture';
import {
  computeCoarseningReference,
  DIRECTED_ARCS,
  HIERARCHY_ARCS,
  HIERARCHY_MASSES,
  MAXIMALITY_ARCS,
  TIE_ARCS
} from './graph-coarsening-reference';

function createContext(nodeCount = 7, slotCapacity = 25, iterations = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let viewCount = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `caller-${viewCount++}`, format, length);
  const output = createCoarseningOutput(view, nodeCount, slotCapacity, iterations);
  const props = {
    id: 'coarsening',
    targetNodeCount: 2,
    maximumIterations: iterations,
    maximumMatchingIterations: 3,
    topology: {
      offsets: view('uint32', nodeCount + 1),
      neighbors: view('uint32', slotCapacity),
      weights: view('float32', slotCapacity)
    },
    nodeWeights: view('float32', nodeCount),
    output
  } satisfies GPUGraphCoarseningProps;
  return {graph, props, view};
}

it('contracts three levels with parallel crossing arcs, a self-loop and an isolated node', () => {
  const result = computeCoarseningReference(HIERARCHY_MASSES, HIERARCHY_ARCS, 2, 4);
  expect(result.converged).toBe(true);
  expect(result.iterationCount).toBe(3);
  expect(result.levels.map(level => level.fineToCoarse)).toEqual([
    [0, 0, 1, 1, 2, 2, 3],
    [0, 0, 1, 2],
    [0, 0, 1]
  ]);
  expect(result.levels[0]).toMatchObject({
    offsets: [0, 2, 4, 6, 6],
    neighbors: [1, 2, 0, 2, 0, 1],
    weights: [10, 1, 10, 7, 1, 7],
    edgeMinimum: [1, 1, 1, 2, 1, 2],
    edgeMaximum: [4, 1, 4, 5, 1, 5],
    nodeWeights: [3, 7, 11, 7],
    diameterUpperBound: [9, 8, 7, 0]
  });
  expect(result.levels[1]).toMatchObject({
    offsets: [0, 1, 2, 2],
    weights: [8, 8],
    edgeMinimum: [1, 1],
    edgeMaximum: [5, 5],
    nodeWeights: [10, 11, 7],
    diameterUpperBound: [21, 7, 0]
  });
  expect(result.levels[2]).toMatchObject({
    offsets: [0, 0, 0],
    originalToCoarse: [0, 0, 0, 0, 0, 0, 1],
    nodeWeights: [21, 7],
    diameterUpperBound: [33, 0]
  });
});

it('breaks proposal ties by destination and clips by ascending follower ID', () => {
  const result = computeCoarseningReference([1, 1, 1, 1, 1, 1], TIE_ARCS, 5, 3);
  // 0 chooses 4 over 5 and 4 chooses 0 over 2, but (1,3) has the first follower.
  expect(result.levels[0].fineToCoarse).toEqual([0, 1, 2, 1, 3, 4]);
  expect(result.levels[0].nodeWeights).toEqual([1, 2, 1, 1, 1]);
  expect(result.iterationCount).toBe(1);
  const fullRound = computeCoarseningReference([1, 1, 1, 1, 1, 1], TIE_ARCS, 4, 3);
  expect(fullRound.levels[0].fineToCoarse).toEqual([0, 1, 2, 1, 0, 3]);
});

it('distinguishes directed stalling, iteration exhaustion and a target met initially', () => {
  const stalled = computeCoarseningReference([1, 1, 1, 1], DIRECTED_ARCS, 1, 3);
  expect(stalled.iterationCount).toBe(2);
  expect(stalled.iterationLimitReached).toBe(false);
  expect(stalled.levels[0]).toMatchObject({
    fineToCoarse: [0, 0, 1, 2],
    offsets: [0, 1, 2, 2],
    neighbors: [1, 2],
    diameterUpperBound: [8, 0, 0]
  });
  const exhausted = computeCoarseningReference(HIERARCHY_MASSES, HIERARCHY_ARCS, 2, 0);
  expect(exhausted).toMatchObject({levels: [], iterationCount: 0, iterationLimitReached: true});
  const reached = computeCoarseningReference(HIERARCHY_MASSES, HIERARCHY_ARCS, 7, 0);
  expect(reached).toMatchObject({levels: [], iterationCount: 0, converged: true});
});

it('continues matching on the same level and withholds a nonmaximal level at budget exhaustion', () => {
  const masses = [1, 1, 1, 1];
  const result = computeCoarseningReference(masses, MAXIMALITY_ARCS, 2, 1, 2);
  expect(result.iterationCount).toBe(1);
  expect(result.converged).toBe(true);
  expect(result.levels[0].fineToCoarse).toEqual([0, 0, 1, 1]);
  expect(computeCoarseningReference(masses, MAXIMALITY_ARCS, 2, 1, 1)).toMatchObject({
    levels: [],
    iterationCount: 1,
    iterationLimitReached: true
  });
});

it('refuses unsupported iteration, target, topology and node-weight shapes', () => {
  const {props, view} = createContext();
  const construct = (overrides: Partial<GPUGraphCoarseningProps>) => () =>
    new GPUGraphCoarsening({...props, ...overrides});
  expect(construct({maximumIterations: 33})).toThrow(/^coarsening maximumIterations.*\[0, 32\]/);
  expect(construct({maximumIterations: -1})).toThrow(/^coarsening maximumIterations.*\[0, 32\]/);
  expect(construct({maximumMatchingIterations: 0})).toThrow(
    /^coarsening maximumMatchingIterations.*\[1, 32\]/
  );
  expect(construct({maximumMatchingIterations: 33})).toThrow(
    /^coarsening maximumMatchingIterations.*\[1, 32\]/
  );
  expect(construct({targetNodeCount: 0})).toThrow(/^coarsening targetNodeCount.*\[1, 7\]/);
  expect(construct({targetNodeCount: 2.5})).toThrow(/^coarsening targetNodeCount.*\[1, 7\]/);
  expect(construct({targetNodeCount: view('uint32', 2)})).toThrow(
    /^coarsening targetNodeCount\.length.*\[1, 1\]/
  );
  expect(construct({targetNodeCount: view('float32', 1) as never})).toThrow(
    /^coarsening targetNodeCount.*packed/
  );
  expect(construct({nodeWeights: view('float32', 6)})).toThrow(
    /^coarsening nodeWeights\.length.*\[7, 7\]/
  );
  expect(construct({nodeWeights: view('uint32', 7) as never})).toThrow(
    /^coarsening nodeWeights.*packed/
  );
  expect(construct({topology: {...props.topology, offsets: view('uint32', 1)}})).toThrow(
    /^coarsening topology\.offsets.*at least two/
  );
  expect(construct({topology: {...props.topology, offsets: view('uint32', 2 ** 20 + 2)}})).toThrow(
    /^coarsening topology node count.*1048576/
  );
  expect(
    construct({topology: {offsets: props.topology.offsets, neighbors: view('uint32', 2 ** 20 + 1)}})
  ).toThrow(/^coarsening topology\.neighbors\.length.*1048576/);
  expect(construct({topology: {...props.topology, weights: view('float32', 2)}})).toThrow(
    /^coarsening topology\.weights length.*topology\.neighbors/
  );
});

it('refuses missing, malformed, unsupported and aliased output destinations', () => {
  const {props, view} = createContext();
  const output = props.output;
  const level = output.levels[0];
  const construct = (overrides: Partial<GPUGraphCoarseningProps['output']>) => () =>
    new GPUGraphCoarsening({...props, output: {...output, ...overrides}});
  expect(construct({levels: []})).toThrow(/^coarsening output\.levels\.length.*\[3, 3\]/);
  expect(construct({levels: undefined})).toThrow(/^coarsening output\.levels must be an array/);
  expect(construct({status: undefined})).toThrow(/^coarsening output\.status must supply/);
  expect(construct({status: {...output.status, overflow: view('uint32', 1)} as never})).toThrow(
    /^coarsening output\.status\.overflow/
  );
  expect(construct({status: {...output.status, count: undefined} as never})).toThrow(
    /^coarsening output\.status\.count must be a packed uint32 view with 1 rows/
  );
  expect(construct({status: {...output.status, complete: view('uint32', 2)}})).toThrow(
    /^coarsening output\.status\.complete\.length.*\[1, 1\]/
  );
  expect(
    construct({
      levels: [{...level, edgeMinimum: view('uint32', 25) as never}, ...output.levels.slice(1)]
    })
  ).toThrow(/^coarsening output\.levels\[0\]\.edgeMinimum.*packed/);
  expect(
    construct({levels: [{...level, fineToCoarse: view('uint32', 6)}, ...output.levels.slice(1)]})
  ).toThrow(/^coarsening output\.levels\[0\]\.fineToCoarse\.length.*\[7, 7\]/);
  expect(
    construct({levels: [{...level, nodeMask: view('uint32', 6)}, ...output.levels.slice(1)]})
  ).toThrow(/^coarsening output\.levels\[0\]\.nodeMask\.length.*\[7, 7\]/);
  expect(
    construct({levels: [{...level, nodeWeights: props.nodeWeights}, ...output.levels.slice(1)]})
  ).toThrow(/^coarsening outputs must not share buffers with inputs.*nodeWeights/);
  expect(construct({status: {...output.status, complete: output.status.converged}})).toThrow(
    /^coarsening output\.status\.complete must use a distinct buffer from output\.status\.converged/
  );
});

it('snapshots view selections and gates matching, with a conservative radix-route node estimate', () => {
  const {graph, props} = createContext(1025, 513, 3);
  recordWGSLKernelNodes(graph);
  const contributor = new GPUGraphCoarsening(props);
  const target = contributor.props.targetNodeCount;
  props.targetNodeCount = 99;
  props.maximumIterations = 0;
  props.output.levels[0].edgeMaximum = props.output.levels[0].edgeMinimum;
  expect(contributor.props.targetNodeCount).toBe(target);
  expect(contributor.props.maximumIterations).toBe(3);
  expect(contributor.props.output.levels[0].edgeMaximum).not.toBe(
    props.output.levels[0].edgeMaximum
  );
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.startsWith('coarsening-level-2-quotient-'))).toBe(true);
  const prefix = 'coarsening-level-0';
  for (const variant of [
    'check-source-row-capacity',
    'edge-owners-and-reciprocal-priorities',
    'round-0-proposal-strength',
    'round-0-proposal-neighbor',
    'dense-labels',
    'csr-offsets',
    'reduce-edge-bounds'
  ]) {
    expect(getWGSLKernelNodeRecord(graph, `${prefix}-${variant}`)?.indirect).toBe(true);
  }
  for (const variant of ['finish-matching', 'publish-edge-count']) {
    expect(getWGSLKernelNodeRecord(graph, `${prefix}-${variant}`)?.invocationCount).toBe(1);
  }
  const variants = [
    'edge-owners-and-reciprocal-priorities',
    'round-0-proposal-neighbor',
    'dense-labels',
    'crossing-neighbors',
    'reduce-edge-bounds',
    'publish-diameter'
  ];
  const expectedIds = new Set(variants.map(name => `${prefix}-${name}`));
  const parsed = getParsedKernelSources(nodes.filter(node => expectedIds.has(node.id)));
  for (const name of variants) {
    const shader = parsed.get(`${prefix}-${name}`);
    expect(shader).toBeDefined();
    expect(findReservedIdentifiers(stripWGSLComments(shader ?? ''))).toEqual([]);
  }
  expect(parsed.get(`${prefix}-reduce-edge-bounds`)).toContain('atomicMin(');
  expect(parsed.get(`${prefix}-reduce-edge-bounds`)).toContain('atomicMax(');
  expect(parsed.get(`${prefix}-publish-diameter`)).toContain('bitcast<u32>(first + second) + 1u');
  expect(parsed.get(`${prefix}-edge-owners-and-reciprocal-priorities`)).toContain(
    'reverseStart + 256u'
  );
});

it('uses only budgeted indexed level entries and refuses length mutation during capture', () => {
  const {graph, props} = createContext(7, 25, 2);
  const [first, second] = props.output.levels;
  const overridden = [first];
  Object.defineProperty(overridden, Symbol.iterator, {
    value: function* iterateLevels() {
      yield first;
      yield second;
    }
  });
  const create = (levels: typeof overridden) =>
    new GPUGraphCoarsening({
      ...props,
      maximumIterations: 1,
      output: {...props.output, levels}
    });
  const contributor = create(overridden);
  expect(contributor.props.output.levels).toHaveLength(1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.some(node => node.id.startsWith('coarsening-level-1-'))).toBe(false);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);

  const mutating = [first];
  Object.defineProperty(mutating, '0', {
    get() {
      mutating.push(second);
      return first;
    }
  });
  expect(() => create(mutating)).toThrow(/^coarsening output\.levels\.length.*\[1, 1\]/);
});

it('declares a physically empty CSR without a sort or a zero-length binding', () => {
  const {graph, props} = createContext(3, 0, 2);
  const nodes = new GPUGraphCoarsening(props).getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toContain('coarsening-no-edge-slots');
  expect(nodes.some(node => node.id.includes('-quotient-'))).toBe(false);
  const empty = nodes.find(node => node.id === 'coarsening-level-0-empty');
  expect(empty?.workload?.maximumInvocationCount).toBe(1);
});
