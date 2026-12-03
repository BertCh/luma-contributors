// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUNetworkNearestPOIs,
  GPUStreetStatistics
} from '../../../src/gpu-network/network-capabilities/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {buildCSR} from '../network-reachability/network-reachability-oracle';
import {
  getNearestPOIsReference,
  getStreetStatisticsReference,
  NEAREST_POI_COUNT,
  NETWORK_EDGES,
  NETWORK_NODE_COUNT,
  POI_IDS,
  POI_NODES,
  QUERY_NODES,
  SEGMENT_ENDPOINT_DISTANCES,
  SEGMENT_LENGTHS,
  STREET_OFFSETS
} from './network-capabilities-oracle';

function createGraphFixture(device: Device, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    emptyAtEnd = false
  ) => {
    const buffer = values.length
      ? createInputBuffer(device, values)
      : createOutputBuffer(device, 0);
    buffers.push(buffer);
    const view = importGraphBuffer(graph, name, buffer, format, values.length);
    return {
      buffer,
      view:
        emptyAtEnd && values.length === 0
          ? graph.createDataView(view.buffer, {format, length: 0, byteOffset: buffer.byteLength})
          : view
    };
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 1);
    const guardWord = 0xa3a4a5a6;
    buffer.write(Uint32Array.of(guardWord), length * 4);
    buffers.push(buffer);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: async () => {
        const guard = await readUint32(buffer, length + 1);
        expect(guard[length], `${name} trailing capacity`).toBe(guardWord);
        return format === 'uint32' ? guard.slice(0, length) : readFloat32(buffer, length);
      }
    };
  };
  return {graph, input, output, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}

it('ranks independent directed queries and rewrites every rank and status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, input, output, destroy} = createGraphFixture(device, 'nearest-pois');
  try {
    const topology = buildCSR(NETWORK_NODE_COUNT, NETWORK_EDGES);
    const rankCount = QUERY_NODES.length * NEAREST_POI_COUNT;
    const poiNodes = input('poi-nodes', 'uint32', POI_NODES);
    const poiIds = input('application-ids', 'uint32', POI_IDS);
    const activeIterations = input('active-iterations', 'uint32', Uint32Array.of(8));
    const rows = output('rows', 'uint32', rankCount);
    const ids = output('ids', 'uint32', rankCount);
    const costs = output('costs', 'float32', rankCount);
    const validity = output('validity', 'uint32', rankCount);
    const converged = output('converged', 'uint32', 1);
    const limitReached = output('limit-reached', 'uint32', 1);
    const iterationCount = output('iteration-count', 'uint32', 1);
    graph.add(
      new GPUNetworkNearestPOIs({
        topology: {
          offsets: input('network-offsets', 'uint32', topology.offsets).view,
          neighbors: input('network-neighbors', 'uint32', topology.neighbors).view,
          weights: input('network-weights', 'float32', topology.weights).view
        },
        queryNodes: input('query-nodes', 'uint32', QUERY_NODES).view,
        poiNodes: poiNodes.view,
        poiIds: poiIds.view,
        activeIterations: activeIterations.view,
        neighborCount: NEAREST_POI_COUNT,
        laneCount: 2,
        maximumIterations: 8,
        localIterations: 1,
        output: {
          poiRows: rows.view,
          poiIds: ids.view,
          costs: costs.view,
          validity: validity.view,
          status: {
            converged: converged.view,
            iterationLimitReached: limitReached.view,
            iterationCount: iterationCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const compare = async (expected: ReturnType<typeof getNearestPOIsReference>) => {
        expect(await rows.read()).toEqual(expected.poiRows);
        expect(await ids.read()).toEqual(expected.poiIds);
        expect(await costs.read()).toEqual(expected.costs);
        expect(await validity.read()).toEqual(expected.validity);
      };
      submitGraph(device, compiled, undefined);
      const expected = getNearestPOIsReference(
        topology,
        QUERY_NODES,
        POI_NODES,
        POI_IDS,
        NEAREST_POI_COUNT
      );
      await compare(expected);
      expect(await converged.read()).toEqual([1]);
      expect(await limitReached.read()).toEqual([0]);
      // At one hop per round the three batches run five, two and zero rounds.
      expect(await iterationCount.read()).toEqual([7]);

      const reversedNodes = POI_NODES.slice().reverse();
      const reversedIds = POI_IDS.slice().reverse();
      poiNodes.buffer.write(reversedNodes);
      poiIds.buffer.write(reversedIds);
      submitGraph(device, compiled, undefined);
      const reordered = getNearestPOIsReference(
        topology,
        QUERY_NODES,
        reversedNodes,
        reversedIds,
        NEAREST_POI_COUNT
      );
      expect(reordered.poiIds).toEqual(expected.poiIds);
      expect(reordered.costs).toEqual(expected.costs);
      expect(reordered.poiRows).not.toEqual(expected.poiRows);
      await compare(reordered);
      expect(await converged.read()).toEqual([1]);
      expect(await iterationCount.read()).toEqual([7]);

      // Early batches still have queued work. The final (invalid query) batch finishes, so the
      // aggregate must preserve exhaustion from an earlier batch.
      activeIterations.buffer.write(Uint32Array.of(1));
      submitGraph(device, compiled, undefined);
      const oneHop = getNearestPOIsReference(
        topology,
        QUERY_NODES,
        reversedNodes,
        reversedIds,
        NEAREST_POI_COUNT,
        1
      );
      expect(oneHop.poiIds.slice(0, 4)).toEqual([40, 700, 1, 0x80000000]);
      expect(oneHop.costs.slice(0, 4)).toEqual([2, 2, 7, 7]);
      await compare(oneHop);
      expect(await converged.read()).toEqual([0]);
      expect(await limitReached.read()).toEqual([1]);
      expect(await iterationCount.read()).toEqual([2]);

      // With zero rounds the seeds still publish cost zero, and all other slots are empty.
      activeIterations.buffer.write(Uint32Array.of(0));
      submitGraph(device, compiled, undefined);
      await compare(
        getNearestPOIsReference(
          buildCSR(NETWORK_NODE_COUNT, []),
          QUERY_NODES,
          reversedNodes,
          reversedIds,
          NEAREST_POI_COUNT
        )
      );
      expect(await iterationCount.read()).toEqual([0]);
      expect(await converged.read()).toEqual([0]);
      expect(await limitReached.read()).toEqual([1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('carries storage costs across default frontier hops and charges no rounds for an invalid-only replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, input, output, destroy} = createGraphFixture(device, 'branching-pois');
  try {
    // Node 2 is enqueued by lane 0 and visited by lane 1 in the next local hop.
    const topology = buildCSR(4, [
      [0, 1, 1],
      [0, 2, 1],
      [2, 3, 1]
    ]);
    const queryNodes = input('queries', 'uint32', Uint32Array.of(0));
    const rows = output('rows', 'uint32', 1);
    const ids = output('ids', 'uint32', 1);
    const costs = output('costs', 'float32', 1);
    const validity = output('validity', 'uint32', 1);
    const converged = output('converged', 'uint32', 1);
    const limitReached = output('limit-reached', 'uint32', 1);
    const iterationCount = output('iteration-count', 'uint32', 1);
    graph.add(
      new GPUNetworkNearestPOIs({
        topology: {
          offsets: input('offsets', 'uint32', topology.offsets).view,
          neighbors: input('neighbors', 'uint32', topology.neighbors).view,
          weights: input('weights', 'float32', topology.weights).view
        },
        queryNodes: queryNodes.view,
        poiNodes: input('poi-nodes', 'uint32', Uint32Array.of(3)).view,
        poiIds: input('poi-ids', 'uint32', Uint32Array.of(23)).view,
        output: {
          poiRows: rows.view,
          poiIds: ids.view,
          costs: costs.view,
          validity: validity.view,
          status: {
            converged: converged.view,
            iterationLimitReached: limitReached.view,
            iterationCount: iterationCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await rows.read()).toEqual([0]);
      expect(await ids.read()).toEqual([23]);
      expect(await costs.read()).toEqual([2]);
      expect(await validity.read()).toEqual([1]);
      expect(await iterationCount.read()).toEqual([1]);
      expect(await converged.read()).toEqual([1]);
      expect(await limitReached.read()).toEqual([0]);

      queryNodes.buffer.write(Uint32Array.of(99));
      submitGraph(device, compiled, undefined);
      expect(await rows.read()).toEqual([0xffffffff]);
      expect(await ids.read()).toEqual([0xffffffff]);
      expect(await costs.read()).toEqual([Infinity]);
      expect(await validity.read()).toEqual([0]);
      expect(await iterationCount.read()).toEqual([0]);
      expect(await converged.read()).toEqual([1]);
      expect(await limitReached.read()).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

function expectStreetFloats(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, row) => {
    if (Number.isNaN(value)) {
      expect(actual[row], `street row ${row}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[row]), `street row ${row}`).toBe(true);
      expect(Math.abs(actual[row] - value), `street row ${row}`).toBeLessThanOrEqual(
        1e-6 * Math.max(1, Math.abs(value))
      );
    }
  });
}

async function checkStreetReplays(
  device: Device,
  frames: readonly {
    offsets: Uint32Array;
    lengths: Float32Array;
    distances: Float32Array;
  }[]
) {
  const {graph, input, output, destroy} = createGraphFixture(device, 'street-statistics');
  try {
    const initial = frames[0];
    const streetCount = initial.offsets.length - 1;
    const offsets = input('street-offsets', 'uint32', initial.offsets);
    const lengths = input('segment-lengths', 'float32', initial.lengths, true);
    const distances = input('segment-distances', 'float32', initial.distances, true);
    const segmentCount = output('segment-count', 'uint32', streetCount);
    const validCount = output('valid-count', 'uint32', streetCount);
    const sum = output('sum', 'float32', streetCount);
    const mean = output('mean', 'float32', streetCount);
    const circuity = output('circuity', 'float32', streetCount);
    const validity = output('validity', 'uint32', streetCount);
    const complete = output('complete', 'uint32', 1);
    graph.add(
      new GPUStreetStatistics({
        streetOffsets: offsets.view,
        segmentLengths: lengths.view,
        segmentEndpointDistances: distances.view,
        output: {
          segmentCount: segmentCount.view,
          validCount: validCount.view,
          sum: sum.view,
          mean: mean.view,
          circuity: circuity.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const [frameIndex, frame] of frames.entries()) {
        if (frameIndex > 0) {
          offsets.buffer.write(frame.offsets);
          if (frame.lengths.length) {
            lengths.buffer.write(frame.lengths);
            distances.buffer.write(frame.distances);
          }
        }
        submitGraph(device, compiled, undefined);
        const expected = getStreetStatisticsReference(
          frame.offsets,
          frame.lengths,
          frame.distances
        );
        expect(await segmentCount.read()).toEqual(expected.segmentCount);
        expect(await validCount.read()).toEqual(expected.validCount);
        expect(await validity.read()).toEqual(expected.validity);
        expect(await complete.read()).toEqual([expected.complete]);
        expectStreetFloats(await sum.read(), expected.sum);
        expectStreetFloats(await mean.read(), expected.mean);
        expectStreetFloats(await circuity.read(), expected.circuity);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
}

it('reduces physical segments, reports range loss and fails closed on malformed street offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const validLengths = Float32Array.of(8, 4, 6, 3, 2, 4, 5, 2, 3, 7);
  const validDistances = Float32Array.of(4, 4, 0, 0, 1, 4, 5, 0, 3, 3);
  const valid = {offsets: STREET_OFFSETS, lengths: validLengths, distances: validDistances};
  const ratioBoundary = {
    offsets: STREET_OFFSETS,
    lengths: Float32Array.of(8, 4, 6, 3, 2, 4, 5, 2, 2 ** 95, 0),
    distances: Float32Array.of(4, 4, 0, 0, 1, 4, 5, 0, 2 ** -32, 0)
  };
  const ratioOverflow = {
    ...ratioBoundary,
    distances: Float32Array.of(4, 4, 0, 0, 1, 4, 5, 0, 2 ** -34, 0)
  };
  await checkStreetReplays(device, [
    {offsets: STREET_OFFSETS, lengths: SEGMENT_LENGTHS, distances: SEGMENT_ENDPOINT_DISTANCES},
    valid,
    {...valid, offsets: Uint32Array.of(0, 3, 2, 4, 8, 10)},
    ratioOverflow,
    ratioBoundary,
    valid
  ]);
});

it('publishes empty street rows with measurements at the end of their backing buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const empty = {
    offsets: Uint32Array.of(0, 0, 0),
    lengths: new Float32Array(),
    distances: new Float32Array()
  };
  await checkStreetReplays(device, [empty, {...empty, offsets: Uint32Array.of(0, 0, 1)}, empty]);
});
