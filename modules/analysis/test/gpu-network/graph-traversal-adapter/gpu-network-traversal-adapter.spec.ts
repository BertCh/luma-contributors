// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPUNetworkAdjacency} from '../../../src/analysis-core/contracts/network-topology';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkTraversalAdapter} from '../../../src/gpu-network/graph-traversal-adapter/index';
import {GPUNetworkNeighborhood} from '../../../src/gpu-network/network-analysis/gpu-network-neighborhood';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/gpu-network-reachability';
import {GPUNetworkSubgraphFilter} from '../../../src/gpu-network/network-subgraph-filter/gpu-network-subgraph-filter';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateDenseTraversal,
  FRACTIONAL_ADJACENCY,
  MISSING_DESTINATION,
  WEIGHTED_ADJACENCY
} from './network-traversal-adapter-oracle';

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const allocate = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number,
    prefix = 0
  ) => {
    const buffer = createOutputBuffer(device, length + prefix);
    buffers.push(buffer);
    const full = importGraphBuffer(graph, name, buffer, format, length + prefix);
    const view = prefix
      ? graph.createDataView(full.buffer, {format, length, byteOffset: prefix * 4})
      : full;
    return {buffer, view};
  };
  return {graph, allocate, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}

function addTraversals(
  {graph, allocate}: ReturnType<typeof createFixture>,
  id: string,
  topology: GPUNetworkTraversalAdapter,
  nodeCount: number
) {
  const startNodes = allocate(`${id}-starts`, 'uint32', 1);
  startNodes.buffer.write(Uint32Array.of(0));
  const hops = allocate(`${id}-radius`, 'uint32', 1);
  hops.buffer.write(Uint32Array.of(2));
  const costs = allocate(`${id}-costs`, 'float32', nodeCount);
  const hopDistances = allocate(`${id}-hop-distances`, 'uint32', nodeCount);
  const edgeMask = allocate(`${id}-edge-mask`, 'uint32', topology.neighbors.length);
  graph.add(
    new GPUNetworkReachability({
      id: `${id}-reach`,
      topology,
      startNodes: startNodes.view,
      maximumIterations: 8,
      localIterations: 1,
      output: {costs: costs.view}
    })
  );
  graph.add(
    new GPUNetworkNeighborhood({
      id: `${id}-neighborhood`,
      topology,
      startNodes: startNodes.view,
      hops: hops.view,
      maximumHops: 2,
      output: {hopDistances: hopDistances.view, edgeMask: edgeMask.view}
    })
  );
  return {costs, hopDistances, edgeMask};
}

it('shares one weighted dense conversion across two traversals and rewrites closed slots on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  try {
    const {graph, allocate} = fixture;
    const adjacency = allocate('matrix', 'float32', 16, 1);
    const offsets = allocate('offsets', 'uint32', 5, 2);
    const neighbors = allocate('destinations', 'uint32', 16, 3);
    const weights = allocate('weights', 'float32', 16, 4);
    adjacency.buffer.write(Float32Array.of(91));
    offsets.buffer.write(Uint32Array.of(79, 83));
    neighbors.buffer.write(Uint32Array.of(17, 29, 41));
    weights.buffer.write(Float32Array.of(-2, -4, -8, -16));
    const adapter = new GPUNetworkTraversalAdapter({
      kind: 'dense',
      nodeCount: 4,
      adjacency: adjacency.view,
      output: {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view}
    });
    graph.add(adapter);
    const {costs, hopDistances, edgeMask} = addTraversals(fixture, 'dense', adapter, 4);

    const closedShortcut = WEIGHTED_ADJACENCY.map(row => row.slice());
    closedShortcut[0][2] = Infinity;
    const reopened = closedShortcut.map(row => row.slice());
    reopened[1][2] = NaN;
    reopened[0][3] = 0;
    const compiled = graph.compile();
    try {
      for (const matrix of [
        WEIGHTED_ADJACENCY,
        closedShortcut,
        reopened,
        FRACTIONAL_ADJACENCY,
        WEIGHTED_ADJACENCY
      ]) {
        const uploaded = Float32Array.from(matrix.flat());
        adjacency.buffer.write(uploaded, adjacency.view.byteOffset);
        submitGraph(device, compiled);
        const expected = evaluateDenseTraversal(uploaded, 4, 0, 2);
        expect(await readUint32(offsets.buffer)).toEqual([79, 83, ...expected.offsets]);
        expect(await readUint32(neighbors.buffer)).toEqual([17, 29, 41, ...expected.neighbors]);
        expect(await readFloat32(weights.buffer)).toEqual([-2, -4, -8, -16, ...expected.weights]);
        expect(await readFloat32(costs.buffer)).toEqual(expected.costs);
        expect(await readUint32(hopDistances.buffer)).toEqual(expected.hopDistances);
        expect(await readUint32(edgeMask.buffer)).toEqual(expected.edgeMask);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes the one-node terminal offset and turns any nonzero uint32 adjacency into a unit edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  try {
    const {graph, allocate} = fixture;
    const adjacency = allocate('matrix', 'uint32', 1);
    const offsets = allocate('offsets', 'uint32', 2);
    const neighbors = allocate('destinations', 'uint32', 1);
    const weights = allocate('weights', 'float32', 1);
    graph.add(
      new GPUNetworkTraversalAdapter({
        kind: 'dense',
        nodeCount: 1,
        adjacency: adjacency.view,
        output: {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view}
      })
    );
    const compiled = graph.compile();
    try {
      for (const cell of [1, 0, 2, 0xffffffff, 0]) {
        const uploaded = Uint32Array.of(cell);
        adjacency.buffer.write(uploaded);
        submitGraph(device, compiled);
        const expected = evaluateDenseTraversal(uploaded, 1, 0, 0);
        expect(await readUint32(offsets.buffer)).toEqual(expected.offsets);
        expect(await readUint32(neighbors.buffer)).toEqual(expected.neighbors);
        expect(await readFloat32(weights.buffer)).toEqual(expected.weights);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves CSR weights and slot order, including a spare destination enabled on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  try {
    const {graph, allocate} = fixture;
    const storage = allocate('csr-storage', 'uint32', 133);
    const weights = allocate('weights', 'float32', 5);
    const offsets = graph.createDataView(storage.view.buffer, {format: 'uint32', length: 5});
    const neighbors = graph.createDataView(storage.view.buffer, {
      format: 'uint32',
      length: 5,
      byteOffset: 256
    });
    const unitWeights = graph.createDataView(storage.view.buffer, {
      format: 'float32',
      length: 5,
      byteOffset: 512
    });
    storage.buffer.write(Uint32Array.of(0, 3, 3, 3, 4));
    storage.buffer.write(Uint32Array.of(2, 3, 3, 2, 1), neighbors.byteOffset);
    weights.buffer.write(Float32Array.of(9, 7, 4, 1, 100));
    const topology = {offsets, neighbors};
    const weighted = new GPUNetworkTraversalAdapter({
      id: 'weighted',
      kind: 'csr',
      topology: {...topology, weights: weights.view}
    });
    const unweighted = new GPUNetworkTraversalAdapter({
      id: 'unit',
      kind: 'csr',
      topology,
      output: {weights: unitWeights}
    });
    graph.add(weighted);
    graph.add(unweighted);
    const weightedResult = addTraversals(fixture, 'weighted', weighted, 4);
    const unitResult = addTraversals(fixture, 'unit', unweighted, 4);
    const compiled = graph.compile();
    try {
      for (const useSpareSlot of [false, true]) {
        if (useSpareSlot) {
          storage.buffer.write(Uint32Array.of(5), 4 * Uint32Array.BYTES_PER_ELEMENT);
        }
        submitGraph(device, compiled);
        // The cheaper 0->3 parallel edge costs 4. The path through 3 to node 2 costs 5.
        // Row 3 reaches node 1 only when the terminal offset includes slot 4.
        expect(await readFloat32(weightedResult.costs.buffer)).toEqual([
          0,
          useSpareSlot ? 104 : Infinity,
          5,
          4
        ]);
        expect(await readFloat32(unitResult.costs.buffer)).toEqual([
          0,
          useSpareSlot ? 2 : Infinity,
          1,
          1
        ]);
        expect((await readFloat32(storage.buffer)).slice(128)).toEqual([1, 1, 1, 1, 1]);
        for (const result of [weightedResult, unitResult]) {
          expect(await readUint32(result.hopDistances.buffer)).toEqual([
            0,
            useSpareSlot ? 2 : MISSING_DESTINATION,
            1,
            1
          ]);
          expect(await readUint32(result.edgeMask.buffer)).toEqual([
            1,
            1,
            1,
            1,
            Number(useSpareSlot)
          ]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('refuses the induced-topology handoff when two edges overflow one stored destination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  try {
    const {graph, allocate} = fixture;
    const offsets = allocate('source-offsets', 'uint32', 4);
    const neighbors = allocate('source-neighbors', 'uint32', 2);
    offsets.buffer.write(Uint32Array.of(0, 2, 2, 2));
    neighbors.buffer.write(Uint32Array.of(1, 2));
    const inducedOffsets = allocate('induced-offsets', 'uint32', 4);
    const inducedNeighbors = allocate('induced-neighbors', 'uint32', 1);
    const overflow = allocate('induced-overflow', 'uint32', 1);
    const weights = allocate('unit-weights', 'float32', 1);
    const inducedTopology = {
      offsets: inducedOffsets.view,
      neighbors: inducedNeighbors.view,
      status: {overflow: overflow.view}
    };
    graph.add(
      new GPUNetworkSubgraphFilter({
        topology: {offsets: offsets.view, neighbors: neighbors.view},
        directed: true,
        output: {
          nodeMask: allocate('node-mask', 'uint32', 3).view,
          edgeMask: allocate('edge-mask', 'uint32', 2).view,
          inducedTopology
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readUint32(inducedOffsets.buffer)).toEqual([0, 2, 2, 2]);
      expect(await readUint32(inducedNeighbors.buffer)).toEqual([1]);
      expect(await readUint32(overflow.buffer)).toEqual([1]);

      const topology: GPUNetworkAdjacency = inducedTopology;
      expect(
        () =>
          new GPUNetworkTraversalAdapter({kind: 'csr', topology, output: {weights: weights.view}})
      ).toThrow(
        'network-traversal-adapter topology.status requires a traversal handoff that preserves producer status'
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
