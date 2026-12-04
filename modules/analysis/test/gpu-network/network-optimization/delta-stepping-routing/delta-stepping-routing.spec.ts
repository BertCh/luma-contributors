// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkTraversalAdapter} from '../../../../src/gpu-network/graph-traversal-adapter/gpu-network-traversal-adapter';
import {GPUNetworkDeltaSteppingRouting} from '../../../../src/gpu-network/network-optimization/delta-stepping-routing/gpu-network-delta-stepping-routing';
import {getGPUNetworkDeltaSteppingRoutingParameterValues} from '../../../../src/gpu-network/network-optimization/delta-stepping-routing/delta-stepping-routing-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  CLOSED_EDGES,
  computeDijkstra,
  NO_PREDECESSOR,
  reconstructRoute,
  REOPEN_LIGHT_BUCKET,
  TEMPORARY_OUT_OF_RANGE,
  TIED_ROUTES,
  type RoutingScene
} from './delta-stepping-routing-oracle';

type RoutingFrame = {scene: RoutingScene; sources: Uint32Array; delta: number};
const UNTOUCHED_WORD = 0xa5a5a5a5;

async function runRouting(
  initial: RoutingFrame,
  {bucketCount = 8, maximumIterations = 24, packRoutingStatus = false} = {},
  replays: RoutingFrame[] = []
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const ownedResources: {destroy(): void}[] = [];
  const importBatchView = <Format extends 'float32' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {
      format,
      length,
      byteOffset: length === 0 ? buffer.byteLength : 0
    });
  };
  const addInput = (data: Uint32Array | Float32Array) => {
    const buffer = createInputBuffer(device, data.length ? data : new Uint32Array(1));
    ownedResources.push(buffer);
    return buffer;
  };
  const addOutput = (length: number) => {
    const capacity = Math.max(1, length);
    const buffer = createOutputBuffer(device, capacity);
    ownedResources.push(buffer);
    buffer.write(new Uint32Array(capacity).fill(UNTOUCHED_WORD));
    return buffer;
  };
  const nodeCount = initial.scene.offsets.length - 1;
  const batchCount = initial.sources.length;
  const rowCount = nodeCount * batchCount;
  const names = [
    'complete',
    'converged',
    'iterationCount',
    'iterationLimitReached',
    'candidateOverflow',
    'invalidCount'
  ] as const;
  try {
    const parameterValues = getGPUNetworkDeltaSteppingRoutingParameterValues(initial.delta);
    const offsets = addInput(initial.scene.offsets);
    const neighbors = addInput(initial.scene.neighbors);
    const weights = addInput(initial.scene.weights);
    const sources = addInput(initial.sources);
    const parameters = new GPUParameterBuffer(device, {
      id: 'delta-parameters',
      format: 'float32',
      length: 1,
      values: parameterValues
    });
    ownedResources.push(parameters);
    const costs = addOutput(rowCount);
    const predecessors = addOutput(rowCount);
    const routingStatus = addOutput(batchCount + Number(packRoutingStatus));
    const diagnosticBuffers = names.map(name =>
      packRoutingStatus && name === 'complete' ? routingStatus : addOutput(1)
    );
    const topology = new GPUNetworkTraversalAdapter({
      kind: 'csr',
      topology: {
        offsets: importGraphBuffer(graph, 'input-offsets', offsets, 'uint32'),
        neighbors: importGraphBuffer(
          graph,
          'input-neighbors',
          neighbors,
          'uint32',
          initial.scene.neighbors.length
        ),
        weights: importGraphBuffer(
          graph,
          'input-weights',
          weights,
          'float32',
          initial.scene.weights.length
        )
      }
    });
    graph.add(topology);
    const routingStatusView = importBatchView('output-status', routingStatus, 'uint32', batchCount);
    const diagnostics = Object.fromEntries(
      names.map((name, index) => [
        name,
        packRoutingStatus && name === 'complete'
          ? graph.createDataView(routingStatusView.buffer, {
              format: 'uint32',
              length: 1,
              byteOffset: batchCount * 4
            })
          : importGraphBuffer(graph, name, diagnosticBuffers[index], 'uint32')
      ])
    );
    graph.add(
      new GPUNetworkDeltaSteppingRouting({
        topology,
        sources: importBatchView('input-sources', sources, 'uint32', batchCount),
        parameters: parameters.importToGraph(graph),
        bucketCount,
        maximumIterations,
        output: {
          costs: importBatchView('output-costs', costs, 'float32', rowCount),
          predecessorEdges: importBatchView(
            'output-predecessors',
            predecessors,
            'uint32',
            rowCount
          ),
          routingStatus: routingStatusView,
          status: {
            ...diagnostics,
            complete: diagnostics['complete'],
            iterationLimitReached: diagnostics['iterationLimitReached'],
            candidateOverflow: diagnostics['candidateOverflow']
          }
        }
      })
    );
    const compiled = await graph.compileAsync();
    try {
      const results = [];
      for (const [frameIndex, frame] of [initial, ...replays].entries()) {
        if (frameIndex > 0) {
          offsets.write(frame.scene.offsets);
          if (frame.scene.neighbors.length) neighbors.write(frame.scene.neighbors);
          if (frame.scene.weights.length) weights.write(frame.scene.weights);
          if (frame.sources.length) sources.write(frame.sources);
          parameters.write(Float32Array.of(frame.delta));
        }
        submitGraph(device, compiled);
        const statusWords = await readUint32(
          routingStatus,
          Math.max(1, batchCount + Number(packRoutingStatus))
        );
        results.push({
          costs: rowCount ? await readFloat32(costs, rowCount) : [],
          predecessorEdges: rowCount ? await readUint32(predecessors, rowCount) : [],
          routingStatus: statusWords.slice(0, batchCount),
          ...(batchCount === 0 && {
            emptyOutputWords: {
              costs: (await readUint32(costs, 1))[0],
              predecessorEdges: (await readUint32(predecessors, 1))[0],
              routingStatus: statusWords[0]
            }
          }),
          status: Object.fromEntries(
            await Promise.all(
              names.map(async (name, index) => [
                name,
                packRoutingStatus && name === 'complete'
                  ? statusWords[batchCount]
                  : (await readUint32(diagnosticBuffers[index], 1))[0]
              ])
            )
          )
        });
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const resource of ownedResources.reverse()) resource.destroy();
  }
}

it('matches per-source Dijkstra costs and original CSR predecessor paths through cycles and ties', async () => {
  const sources = Uint32Array.of(0, 9, 1, 0);
  const [result] = await runRouting({scene: TIED_ROUTES, sources, delta: 2}, {bucketCount: 3});
  const nodeCount = TIED_ROUTES.offsets.length - 1;
  expect(result.routingStatus).toEqual([0, 0, 0, 0]);
  expect(result.status).toMatchObject({
    complete: 1,
    converged: 1,
    invalidCount: 0,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
  for (const [batchRow, source] of sources.entries()) {
    const expected = computeDijkstra(TIED_ROUTES, source);
    const first = batchRow * nodeCount;
    const costs = result.costs.slice(first, first + nodeCount);
    const predecessors = result.predecessorEdges.slice(first, first + nodeCount);
    expect(costs).toEqual(expected.costs);
    expect(predecessors).toEqual(expected.predecessorEdges);
    for (const [node, distance] of costs.entries()) {
      if (!Number.isFinite(distance)) continue;
      const path = reconstructRoute(TIED_ROUTES, predecessors, source, node);
      expect(path).toEqual(reconstructRoute(TIED_ROUTES, expected.predecessorEdges, source, node));
      expect(path.reduce((cost, edgeSlot) => cost + TIED_ROUTES.weights[edgeSlot], 0)).toBe(
        distance
      );
    }
  }
});

it('reopens decreased light labels and uses their final values on heavy edges', async () => {
  const [result] = await runRouting({
    scene: REOPEN_LIGHT_BUCKET,
    sources: Uint32Array.of(0),
    delta: 2
  });
  expect(result).toMatchObject({
    ...computeDijkstra(REOPEN_LIGHT_BUCKET, 0),
    routingStatus: [0],
    status: {complete: 1, iterationCount: 13}
  });
  expect(result.costs).toEqual([0, 1, 0.5, 6, 6, 1]);
});

it('supersedes an out-of-range label stored by an earlier heavy dispatch', async () => {
  const [result] = await runRouting(
    {scene: TEMPORARY_OUT_OF_RANGE, sources: Uint32Array.of(0), delta: 2},
    {bucketCount: 3}
  );
  expect(result).toMatchObject({
    costs: [0, 3, 4],
    predecessorEdges: [NO_PREDECESSOR, 0, 2],
    routingStatus: [0],
    status: {complete: 1, candidateOverflow: 0, iterationLimitReached: 0}
  });
  expect(result).toMatchObject(computeDijkstra(TEMPORARY_OUT_OF_RANGE, 0));
});

it('publishes per-source bucket overflow and tentative paths independently of a complete source', async () => {
  const [result] = await runRouting(
    {scene: REOPEN_LIGHT_BUCKET, sources: Uint32Array.of(0, 5), delta: 2},
    {bucketCount: 3}
  );
  expect(result.routingStatus).toEqual([3, 0]);
  expect(result.costs).toEqual([
    0,
    1,
    0.5,
    6,
    Infinity,
    1,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    0
  ]);
  expect(reconstructRoute(REOPEN_LIGHT_BUCKET, result.predecessorEdges.slice(0, 6), 0, 3)).toEqual([
    1, 4, 2
  ]);
  expect(result.predecessorEdges[4]).toBe(NO_PREDECESSOR);
  expect(result.status).toMatchObject({
    complete: 0,
    converged: 0,
    iterationLimitReached: 0,
    candidateOverflow: 1,
    invalidCount: 0
  });
});

it('publishes the seed and the available partial routes at zero and one iteration', async () => {
  const frame = {scene: REOPEN_LIGHT_BUCKET, sources: Uint32Array.of(0), delta: 2};
  const [zero] = await runRouting(frame, {maximumIterations: 0});
  const [one] = await runRouting(frame, {maximumIterations: 1});
  expect(zero).toMatchObject({
    costs: [0, Infinity, Infinity, Infinity, Infinity, Infinity],
    predecessorEdges: Array(6).fill(NO_PREDECESSOR),
    routingStatus: [2],
    status: {
      complete: 0,
      converged: 0,
      iterationLimitReached: 1,
      candidateOverflow: 0,
      iterationCount: 0
    }
  });
  expect(one).toMatchObject({
    costs: [0, 1.5, 0.5, Infinity, Infinity, Infinity],
    predecessorEdges: [NO_PREDECESSOR, 0, 1, NO_PREDECESSOR, NO_PREDECESSOR, NO_PREDECESSOR],
    routingStatus: [2],
    status: {
      complete: 0,
      converged: 0,
      iterationLimitReached: 1,
      candidateOverflow: 0,
      iterationCount: 2
    }
  });
});

it('processes a cost equal to delta as light and publishes to shared status storage', async () => {
  const scene = {
    offsets: Uint32Array.of(0, 2, 2, 2),
    neighbors: Uint32Array.of(1, 2),
    weights: Float32Array.of(2, 3)
  };
  const [result] = await runRouting(
    {scene, sources: Uint32Array.of(0), delta: 2},
    {maximumIterations: 1, packRoutingStatus: true}
  );
  expect(result).toMatchObject({
    costs: [0, 2, Infinity],
    predecessorEdges: [NO_PREDECESSOR, 0, NO_PREDECESSOR],
    routingStatus: [2],
    status: {complete: 0, iterationLimitReached: 1, candidateOverflow: 0}
  });
});

it('uses exact binary32 bucket boundaries and clears overflow on a successful replay', async () => {
  const scene = {
    offsets: Uint32Array.of(0, 1, 2, 2),
    neighbors: Uint32Array.of(1, 2),
    weights: Float32Array.of(6 + 2 ** -21, 0)
  };
  const frame = {scene, sources: Uint32Array.of(0), delta: 2 + 2 ** -22};
  const [below, above, restored] = await runRouting(frame, {bucketCount: 3}, [
    {...frame, scene: {...scene, weights: Float32Array.of(6 + 2 ** -20, 0)}},
    frame
  ]);
  expect(below.routingStatus).toEqual([0]);
  expect(below.costs).toEqual([0, 6 + 2 ** -21, 6 + 2 ** -21]);
  expect(above.routingStatus).toEqual([3]);
  expect(above.costs).toEqual([0, 6 + 2 ** -20, Infinity]);
  expect(above.status).toEqual({
    complete: 0,
    converged: 0,
    invalidCount: 0,
    iterationCount: 4,
    iterationLimitReached: 0,
    candidateOverflow: 1
  });
  expect(restored).toEqual(below);
  expect(restored.status).toEqual({
    complete: 1,
    converged: 1,
    invalidCount: 0,
    iterationCount: 8,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
});

it('reports arithmetic overflow as code 1 with no bucket loss and resets it on replay', async () => {
  const largeCost = 2 ** 127;
  const scene = {
    offsets: Uint32Array.of(0, 1, 2, 2),
    neighbors: Uint32Array.of(1, 2),
    weights: Float32Array.of(largeCost, largeCost)
  };
  const frame = {scene, sources: Uint32Array.of(0, 2), delta: largeCost};
  const [overflow, heavyOverflow, success] = await runRouting(frame, {}, [
    {...frame, delta: largeCost / 2},
    {...frame, scene: {...scene, weights: Float32Array.of(largeCost, 0)}}
  ]);
  expect(overflow.routingStatus).toEqual([1, 0]);
  expect(overflow.costs).toEqual([0, largeCost, Infinity, Infinity, Infinity, 0]);
  expect(overflow.predecessorEdges).toEqual([
    NO_PREDECESSOR,
    0,
    NO_PREDECESSOR,
    NO_PREDECESSOR,
    NO_PREDECESSOR,
    NO_PREDECESSOR
  ]);
  expect(overflow.status).toEqual({
    complete: 0,
    converged: 0,
    invalidCount: 1,
    iterationCount: 6,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
  expect(heavyOverflow).toEqual(overflow);
  expect(success.routingStatus).toEqual([0, 0]);
  expect(success.status).toEqual({
    complete: 1,
    converged: 1,
    invalidCount: 0,
    iterationCount: 8,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
});

it('preserves subnormal costs and rounds halfway route sums to even', async () => {
  const unit = 2 ** -149;
  const normal = 2 ** -125;
  const scene = {
    offsets: Uint32Array.of(0, 1, 2, 3, 4, 5, 5),
    neighbors: Uint32Array.of(1, 2, 3, 4, 5),
    weights: Float32Array.of(unit, unit, normal, unit, unit)
  };
  const [result] = await runRouting({scene, sources: Uint32Array.of(0), delta: normal});
  expect(result.routingStatus).toEqual([0]);
  expect(result.costs).toEqual([
    0,
    unit,
    2 * unit,
    normal + 2 * unit,
    normal + 4 * unit,
    normal + 4 * unit
  ]);
  expect(result.predecessorEdges).toEqual([NO_PREDECESSOR, 0, 1, 2, 3, 4]);
  expect(result).toMatchObject(computeDijkstra(scene, 0));
});

it('rewrites results after invalid sources, bad CSR and invalid delta', async () => {
  const frame = {scene: REOPEN_LIGHT_BUCKET, sources: Uint32Array.of(0, 5), delta: 2};
  const invalidOffsets = Uint32Array.of(0, 2, 4, 3, 6, 6, 6);
  const [first, source, offsets, delta, restored] = await runRouting(frame, {}, [
    {...frame, sources: Uint32Array.of(99, 5)},
    {...frame, scene: {...frame.scene, offsets: invalidOffsets}},
    {...frame, delta: 0},
    frame
  ]);
  expect(first.routingStatus).toEqual([0, 0]);
  expect(source.routingStatus).toEqual([1, 0]);
  expect(source.costs.slice(0, 6)).toEqual(Array(6).fill(Infinity));
  expect(source.predecessorEdges.slice(0, 6)).toEqual(Array(6).fill(NO_PREDECESSOR));
  expect(source.status).toMatchObject({complete: 0, invalidCount: 1});
  for (const result of [offsets, delta]) {
    expect(result.routingStatus).toEqual([1, 1]);
    expect(result.costs).toEqual(Array(12).fill(Infinity));
    expect(result.predecessorEdges).toEqual(Array(12).fill(NO_PREDECESSOR));
    expect(result.status).toEqual({
      complete: 0,
      converged: 0,
      invalidCount: 2,
      iterationCount: 0,
      iterationLimitReached: 0,
      candidateOverflow: 0
    });
  }
  expect(restored).toEqual(first);
});

it('skips closed edges on reachable and disconnected rows without invalidating either source', async () => {
  const sources = Uint32Array.of(0, 2);
  const [result] = await runRouting({scene: CLOSED_EDGES, sources, delta: 2});
  const expected = Array.from(sources, source => computeDijkstra(CLOSED_EDGES, source));
  expect(result.routingStatus).toEqual([0, 0]);
  expect(result.costs).toEqual([0, 1, Infinity, Infinity, Infinity, 0]);
  expect(result.costs).toEqual(expected.flatMap(reference => reference.costs));
  expect(result.predecessorEdges).toEqual(
    expected.flatMap(reference => reference.predecessorEdges)
  );
  expect(result.status).toMatchObject({
    complete: 1,
    converged: 1,
    invalidCount: 0,
    iterationLimitReached: 0,
    candidateOverflow: 0
  });
});

it('handles skipped slots, isolated vertices and a wide CSR row with deterministic parallel ties', async () => {
  const parallelCount = 257;
  const offsets = Uint32Array.of(
    0,
    0,
    parallelCount,
    parallelCount,
    parallelCount,
    parallelCount + 1
  );
  const neighbors = new Uint32Array(parallelCount + 2).fill(4);
  const weights = new Float32Array(parallelCount + 2).fill(1);
  neighbors[0] = NO_PREDECESSOR;
  neighbors[parallelCount] = 2;
  weights[0] = Infinity;
  weights[parallelCount] = 0;
  weights[parallelCount + 1] = NaN; // Spare edge capacity beyond the terminal offset.
  const scene = {offsets, neighbors, weights};
  const [result] = await runRouting({scene, sources: Uint32Array.of(1), delta: 1});
  expect(result).toMatchObject({
    ...computeDijkstra(scene, 1),
    routingStatus: [0],
    status: {complete: 1, invalidCount: 0}
  });
  expect(result.predecessorEdges).toEqual([
    NO_PREDECESSOR,
    NO_PREDECESSOR,
    parallelCount,
    NO_PREDECESSOR,
    1
  ]);
});

it('selects pending vertices beyond the first reduction lane tile for each source', async () => {
  const nodeCount = 300;
  const offsets = new Uint32Array(nodeCount + 1).fill(1);
  offsets[0] = 0;
  offsets[nodeCount] = 2;
  const scene = {
    offsets,
    neighbors: Uint32Array.of(nodeCount - 1, 2),
    weights: Float32Array.of(3, 4)
  };
  const sources = Uint32Array.of(0, nodeCount - 1);
  const [result] = await runRouting({scene, sources, delta: 2});
  const references = Array.from(sources, source => computeDijkstra(scene, source));
  expect(result.routingStatus).toEqual([0, 0]);
  expect(result.costs).toEqual(references.flatMap(reference => reference.costs));
  expect(result.predecessorEdges).toEqual(
    references.flatMap(reference => reference.predecessorEdges)
  );
  expect(result.costs[2]).toBe(7);
  expect(result.costs[nodeCount + 2]).toBe(4);
});

it('certifies empty batches with end-of-buffer slices and valid edgeless searches', async () => {
  const scene = {
    offsets: Uint32Array.of(0, 0, 0),
    neighbors: new Uint32Array(),
    weights: new Float32Array()
  };
  const [empty] = await runRouting({scene, sources: new Uint32Array(), delta: 1});
  const [edgeless] = await runRouting(
    {scene, sources: Uint32Array.of(1), delta: 1},
    {maximumIterations: 0}
  );
  expect(empty).toEqual({
    costs: [],
    predecessorEdges: [],
    routingStatus: [],
    emptyOutputWords: {
      costs: UNTOUCHED_WORD,
      predecessorEdges: UNTOUCHED_WORD,
      routingStatus: UNTOUCHED_WORD
    },
    status: {
      complete: 1,
      converged: 1,
      invalidCount: 0,
      iterationCount: 0,
      iterationLimitReached: 0,
      candidateOverflow: 0
    }
  });
  expect(edgeless).toMatchObject({
    costs: [Infinity, 0],
    predecessorEdges: [NO_PREDECESSOR, NO_PREDECESSOR],
    routingStatus: [0],
    status: {complete: 1, iterationCount: 0}
  });
});

it('clears exhaustion when replay leaves only spare slots or closed edges', async () => {
  const scene = {
    offsets: Uint32Array.of(0, 1, 1),
    neighbors: Uint32Array.of(1),
    weights: Float32Array.of(1)
  };
  const frame = {scene, sources: Uint32Array.of(0), delta: 1};
  const [exhausted, spare, closed, restored] = await runRouting(frame, {maximumIterations: 0}, [
    {...frame, scene: {...scene, offsets: Uint32Array.of(0, 0, 0)}},
    {...frame, scene: {...scene, weights: Float32Array.of(NaN)}},
    frame
  ]);
  expect(exhausted.routingStatus).toEqual([2]);
  expect(exhausted.status).toEqual({
    complete: 0,
    converged: 0,
    invalidCount: 0,
    iterationCount: 0,
    iterationLimitReached: 1,
    candidateOverflow: 0
  });
  for (const result of [spare, closed]) {
    expect(result).toEqual({
      costs: [0, Infinity],
      predecessorEdges: [NO_PREDECESSOR, NO_PREDECESSOR],
      routingStatus: [0],
      status: {
        complete: 1,
        converged: 1,
        invalidCount: 0,
        iterationCount: 0,
        iterationLimitReached: 0,
        candidateOverflow: 0
      }
    });
  }
  expect(restored).toEqual(exhausted);
});

it('releases setup buffers when allocation fails after the parameter buffer and first output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allocate = device.createBuffer.bind(device);
  const allocated: ReturnType<typeof allocate>[] = [];
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if (allocated.length === 6) throw new Error('injected routing buffer allocation failure');
    const buffer = allocate(props);
    allocated.push(buffer);
    return buffer;
  });
  const frame = {scene: CLOSED_EDGES, sources: Uint32Array.of(0), delta: 1};
  try {
    await expect(runRouting({...frame, delta: 0})).rejects.toThrow(/delta must be a finite number/);
    expect(allocation).not.toHaveBeenCalled();
    await expect(runRouting(frame)).rejects.toThrow('injected routing buffer allocation failure');
    expect(allocated).toHaveLength(6);
    expect(allocated.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    allocation.mockRestore();
    for (const buffer of allocated) {
      if (!buffer.destroyed) buffer.destroy();
    }
  }
});
