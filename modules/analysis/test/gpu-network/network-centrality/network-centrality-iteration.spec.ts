// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createNetworkCentralityContinuation,
  createNetworkCentralityIterationBatchPilot
} from '../../../src/gpu-network/network-centrality/network-centrality-continuation';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getCentralityIterationReference,
  ITERATION_EDGES,
  ITERATION_NODE_COUNT,
  ITERATION_REPLAYS,
  type IterationTestBudget
} from './network-centrality-iteration-reference';
import {buildCentralityCSRs} from './network-centrality-oracle';

function floatWords(values: ArrayLike<number>): number[] {
  return Array.from(new Uint32Array(Float32Array.from(values).buffer));
}

function floats(words: number[]): Float32Array {
  return new Float32Array(Uint32Array.from(words).buffer);
}

function expectFloats(words: number[], expected: number[]) {
  expect(words).toHaveLength(expected.length);
  const values = floats(words);
  for (const [index, value] of expected.entries()) {
    expect(values[index]).toBeCloseTo(value, 5);
  }
}

function createCentralityTestFixture(
  device: Device,
  nodeCount: number,
  edges: readonly (readonly [number, number, number])[],
  pivotValues: Uint32Array
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const {forward, reverse} = buildCentralityCSRs(nodeCount, edges);
  const input = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  };
  const port = <Format extends 'uint32' | 'float32'>(name: string, format: Format, length = 1) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const topology = (name: string, rows: typeof forward) => ({
    offsets: input(`${name}-offsets`, 'uint32', rows.offsets).view,
    neighbors: input(`${name}-neighbors`, 'uint32', rows.neighbors).view,
    weights: input(`${name}-weights`, 'float32', rows.weights).view
  });
  const forwardTopology = topology('forward', forward);
  const reverseTopology = topology('reverse', reverse);
  const pivots = input('pivots', 'uint32', pivotValues);
  const betweenness = port('betweenness', 'float32', nodeCount);
  const edgeBetweenness = port('edge-betweenness', 'float32', edges.length);
  const closeness = port('closeness', 'float32', pivotValues.length);
  const harmonicCloseness = port('harmonic-closeness', 'float32', pivotValues.length);
  const reachedCounts = port('reached-counts', 'uint32', pivotValues.length);
  const converged = port('converged', 'uint32');
  const iterationLimitReached = port('iteration-limit-reached', 'uint32');
  const zeroWeightCycle = port('zero-weight-cycle', 'uint32');
  const approximation = port('approximation', 'uint32');
  return {
    graph,
    buffers,
    forward,
    reverse,
    pivots,
    outputs: [
      betweenness,
      edgeBetweenness,
      closeness,
      harmonicCloseness,
      reachedCounts,
      converged,
      iterationLimitReached,
      zeroWeightCycle,
      approximation
    ],
    props: {
      topology: forwardTopology,
      reverseTopology,
      pivotNodes: pivots.view,
      output: {
        betweenness: betweenness.view,
        edgeBetweenness: edgeBetweenness.view,
        closeness: closeness.view,
        harmonicCloseness: harmonicCloseness.view,
        reachedCounts: reachedCounts.view,
        status: {
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view,
          zeroWeightCycle: zeroWeightCycle.view,
          approximation: approximation.view
        }
      }
    }
  };
}

async function runIterationRoute(
  device: Device,
  maximumIterations: IterationTestBudget,
  iterationBatch: boolean,
  localIterations = 1,
  replays: readonly {pivot: number; reset: boolean}[] = ITERATION_REPLAYS
) {
  const id = 'centrality-iteration-test';
  const {graph, buffers, forward, reverse, pivots, outputs, props} = createCentralityTestFixture(
    device,
    ITERATION_NODE_COUNT,
    ITERATION_EDGES,
    Uint32Array.of(0)
  );
  const owned = new Map<string, Buffer>();
  type Read = {
    buffer: Buffer;
    method: 'readAsync' | 'mapAndReadAsync';
    offset?: number;
    length?: number;
    count?: number;
  };
  const observations: Read[] = [];
  const restoreReads: (() => void)[] = [];
  let recordingReads = false;
  const observeReads = (buffer: Buffer) => {
    let insideReadAsync = false;
    const readAsync = buffer.readAsync.bind(buffer);
    const mappedRead = buffer.mapAndReadAsync.bind(buffer);
    const read = vi.spyOn(buffer, 'readAsync').mockImplementation((offset, length) => {
      const observation: Read = {buffer, method: 'readAsync', offset, length};
      if (recordingReads) observations.push(observation);
      // WebGPU readAsync enters mapAndReadAsync synchronously, so record that as one read.
      insideReadAsync = true;
      try {
        return readAsync(offset, length).then(bytes => {
          if (bytes.byteLength === 4) {
            observation.count = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
          }
          return bytes;
        });
      } finally {
        insideReadAsync = false;
      }
    });
    const map = vi
      .spyOn(buffer, 'mapAndReadAsync')
      .mockImplementation((callback, offset, length) => {
        if (recordingReads && !insideReadAsync) {
          observations.push({buffer, method: 'mapAndReadAsync', offset, length});
        }
        return mappedRead(callback, offset, length);
      });
    restoreReads.push(() => {
      read.mockRestore();
      map.mockRestore();
    });
  };
  for (const buffer of buffers) observeReads(buffer);
  const createBuffer = device.createBuffer.bind(device);
  const capture = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
    const buffer = createBuffer(bufferProps);
    const name = buffer.id.startsWith(`${id}-`) ? buffer.id.slice(id.length + 1) : '';
    if (name) owned.set(name, buffer);
    observeReads(buffer);
    return buffer;
  });
  let runner: ReturnType<typeof createNetworkCentralityContinuation> | undefined;
  try {
    const createRunner = iterationBatch
      ? createNetworkCentralityIterationBatchPilot
      : createNetworkCentralityContinuation;
    runner = createRunner(graph, {
      ...props,
      id,
      maximumIterations,
      roundsPerStep: 3,
      localIterations,
      sampling: 'sampled',
      iterationBatch
    });
    const readSnapshot = async () => {
      const output = await Promise.all(outputs.map(({buffer}) => readUint32(buffer)));
      const [costs, scratch, exponents, adjacency, queues, signal] = await Promise.all(
        ['costs', 'scratch', 'exponents', 'adjacency', 'queues', 'signal'].map(name =>
          readUint32(owned.get(name)!)
        )
      );
      const [count, cycle, parity] = signal;
      const queueBase = parity * ITERATION_NODE_COUNT;
      const reverseOffsetStart = forward.offsets.length + 2 * forward.neighbors.length;
      const reverseNeighborStart = reverseOffsetStart + reverse.offsets.length;
      const reverseWeightStart = reverseNeighborStart + reverse.neighbors.length;
      const packedPredecessors = adjacency.slice(reverseOffsetStart);
      const costValues = floats(costs);
      const reverseWeights = floats(adjacency.slice(reverseWeightStart));
      const predecessors = Array.from(costValues, (_, node) => {
        const first = adjacency[reverseOffsetStart + node];
        const last = adjacency[reverseOffsetStart + node + 1];
        const rows: number[] = [];
        for (let edge = first; edge < last; edge++) {
          const predecessor = adjacency[reverseNeighborStart + edge];
          if (
            predecessor !== node &&
            Number.isFinite(costValues[node]) &&
            Math.fround(costValues[predecessor] + reverseWeights[edge]) === costValues[node] &&
            (costValues[predecessor] < costValues[node] || reverseWeights[edge] === 0)
          ) {
            rows.push(predecessor);
          }
        }
        return rows;
      });
      return {
        words: {
          output,
          costs,
          scratch,
          exponents,
          packedPredecessors,
          predecessors,
          liveFrontier: queues
            .slice(queueBase, queueBase + count)
            .sort((left, right) => left - right),
          cycle
        },
        parity
      };
    };
    const snapshots: (Awaited<ReturnType<typeof readSnapshot>> & {searchReads: number[]})[] = [];
    for (const {pivot, reset} of replays) {
      pivots.buffer.write(Uint32Array.of(pivot));
      recordingReads = true;
      try {
        await runner.runBatch({reset});
      } finally {
        recordingReads = false;
      }
      const reads = observations.splice(0);
      const searchWindows = pivot === 0 && localIterations === 1 ? 2 : 1;
      const {acknowledgementCounts: dependencyCounts} = getCentralityIterationReference(
        pivot,
        maximumIterations
      );
      const expectedBuffers = [
        ...Array.from({length: searchWindows}, () => 'signal'),
        ...dependencyCounts.map(() => (iterationBatch ? 'iteration-active' : 'signal'))
      ];
      expect(
        reads.map(({buffer, method, offset, length}) => [buffer.id, method, offset, length])
      ).toEqual(expectedBuffers.map(name => [`${id}-${name}`, 'readAsync', 0, 4]));
      for (const [index, name] of expectedBuffers.entries()) {
        expect(reads[index].buffer).toBe(owned.get(name));
      }
      if (iterationBatch) {
        expect(reads.slice(searchWindows).map(read => read.count)).toEqual(dependencyCounts);
      }
      const searchReads = reads.slice(0, searchWindows).map(read => read.count!);
      snapshots.push({...(await readSnapshot()), searchReads});
    }
    return snapshots;
  } finally {
    capture.mockRestore();
    for (const restore of restoreReads) restore();
    try {
      runner?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
}

it.each([
  4, 5, 7
] as const)('matches the conditioned route across replays with a %i-round budget', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const conditioned = await runIterationRoute(device, maximumIterations, false);
  const gated = await runIterationRoute(device, maximumIterations, true);
  const {reverse} = buildCentralityCSRs(ITERATION_NODE_COUNT, ITERATION_EDGES);
  let expectedNodes = new Array<number>(ITERATION_NODE_COUNT).fill(0);
  let expectedEdges = new Array<number>(ITERATION_EDGES.length).fill(0);
  let expectedConverged = 1;
  let expectedExhausted = 0;
  let expectedCycle = 0;
  for (const [index, {pivot, reset}] of ITERATION_REPLAYS.entries()) {
    const snapshot = gated[index];
    const reference = getCentralityIterationReference(pivot, maximumIterations);
    expect(snapshot.words).toEqual(conditioned[index].words);
    // A three-round window without early gating would write odd parity after two live rounds.
    expect(snapshot.parity).toBe(reference.iterationLimitReached);
    expect(snapshot.words.costs).toEqual(floatWords(reference.costs));
    expect(snapshot.words.packedPredecessors).toEqual([
      ...reverse.offsets,
      ...reverse.neighbors,
      ...floatWords(reverse.weights)
    ]);
    expect(snapshot.words.predecessors).toEqual(reference.predecessors);
    expect(snapshot.words.liveFrontier).toEqual(reference.liveFrontier);
    expect(snapshot.words.scratch.slice(0, 2 * ITERATION_NODE_COUNT)).toEqual([
      ...floatWords(reference.sigma.map(value => Number(value > 0))),
      ...reference.remaining
    ]);
    expectFloats(snapshot.words.scratch.slice(2 * ITERATION_NODE_COUNT), reference.delta);
    expect(snapshot.words.exponents).toEqual(reference.sigma.map(value => Number(value === 2)));

    expectedNodes = reference.betweenness.map(
      (value, node) => value + (reset ? 0 : expectedNodes[node])
    );
    expectedEdges = reference.edgeBetweenness.map(
      (value, edge) => value + (reset ? 0 : expectedEdges[edge])
    );
    expectedConverged = Math.min(reset ? 1 : expectedConverged, reference.converged);
    expectedExhausted = Math.max(reset ? 0 : expectedExhausted, reference.iterationLimitReached);
    expectedCycle = Math.max(reset ? 0 : expectedCycle, reference.zeroWeightCycle);
    const [nodes, edges, close, harmonic, ...status] = snapshot.words.output;
    expectFloats(nodes, expectedNodes);
    expectFloats(edges, expectedEdges);
    expect(floats(close)[0]).toBeCloseTo(reference.closeness, 6);
    expect(floats(harmonic)[0]).toBeCloseTo(reference.harmonicCloseness, 6);
    expect(status).toEqual([
      [reference.reachedCount],
      [expectedConverged],
      [expectedExhausted],
      [expectedCycle],
      [1]
    ]);
  }
});

it('publishes gated dependency exhaustion after the cost search has drained', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const replays = [{pivot: 0, reset: true}];
  // Two local search hops drain this graph within three rounds. Sigma and delta still
  // process five levels, so their fourth round leaves a nonempty boundary.
  const [gated] = await runIterationRoute(device, 4, true, 2, replays);
  const [conditioned] = await runIterationRoute(device, 4, false, 2, replays);
  const reference = getCentralityIterationReference(0, 4);
  expect(gated.searchReads).toEqual([0]);
  expect(conditioned.searchReads).toEqual([0]);
  expect(gated.words).toEqual(conditioned.words);
  expect(gated.words.liveFrontier).toEqual([0]);
  const [nodes, edges, , , reached, converged, iterationLimitReached, zeroWeightCycle] =
    gated.words.output;
  expectFloats(nodes, reference.betweenness);
  expectFloats(edges, reference.edgeBetweenness);
  expect(reached).toEqual([6]);
  expect(converged).toEqual([0]);
  expect(iterationLimitReached).toEqual([1]);
  expect(zeroWeightCycle).toEqual([0]);
});

it('processes both frontier chunks on a 130-node star with two pivot lanes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nodeCount = 130;
  const edges = Array.from({length: nodeCount - 1}, (_, slot) => [0, slot + 1, 1] as const);
  const {graph, props, buffers, outputs} = createCentralityTestFixture(
    device,
    nodeCount,
    edges,
    Uint32Array.of(0, 0)
  );
  let runner: ReturnType<typeof createNetworkCentralityIterationBatchPilot> | undefined;
  try {
    runner = createNetworkCentralityIterationBatchPilot(graph, {
      ...props,
      iterationBatch: true,
      maximumIterations: 2,
      roundsPerStep: 1,
      localIterations: 1
    });
    await runner.runBatch();
    const [nodes, links, closeness, harmonic, reached, converged, limited, cycle] =
      await Promise.all(outputs.map(({buffer}) => readUint32(buffer)));
    // Each leaf is a shortest-path endpoint from both pivots. Losing either of the
    // last two queue entries reduces its edge score even if the frontier reports empty.
    expectFloats(nodes, new Array<number>(nodeCount).fill(0));
    expectFloats(links, new Array<number>(edges.length).fill(2));
    expectFloats(closeness, [1, 1]);
    expectFloats(harmonic, [129, 129]);
    expect(reached).toEqual([130, 130]);
    expect(converged).toEqual([1]);
    expect(limited).toEqual([0]);
    expect(cycle).toEqual([0]);
  } finally {
    try {
      runner?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});
