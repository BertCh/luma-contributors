// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkNoding} from '../../../src/gpu-network/network-noding/index';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {flattenLines, type Point} from '../../gpu-spatial-analysis/line-split/line-split-harness';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOptimizationHarness} from '../network-optimization/optimization-test-harness';

it('reuses noding outputs for intersecting lines then one smaller live road', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const positions = harness.input('float32x2', Float32Array.of(0, 0, 4, 0, 2, -2, 2, 2));
  const lineOffsets = harness.input('uint32', Uint32Array.of(0, 2, 4));
  const pieceCapacity = 8;
  const nodeCapacity = 8;
  const pieces = {
    geometry: {
      kind: 'lines' as const,
      positions: harness.output('float32x2', 32),
      lineOffsets: harness.output('uint32', 9)
    },
    sourceFeatureIds: harness.output('uint32', pieceCapacity),
    sourcePartRows: harness.output('uint32', pieceCapacity),
    sourceFeatureRows: harness.output('uint32', pieceCapacity),
    status: {count: harness.output('uint32', 1), overflow: harness.output('uint32', 1)}
  };
  const nodes = {
    positions: harness.output('float32x2', nodeCapacity),
    status: {count: harness.output('uint32', 1), requiredCount: harness.output('uint32', 1)}
  };
  const edges = {
    fromNodes: harness.output('uint32', pieceCapacity),
    toNodes: harness.output('uint32', pieceCapacity),
    lengths: harness.output('float32', pieceCapacity)
  };
  const topology = {
    offsets: harness.output('uint32', 9),
    neighbors: harness.output('uint32', 16),
    weights: harness.output('float32', 16),
    edgeIds: harness.output('uint32', 16)
  };
  // These provenance ports require the staged line-feature/noding implementation.
  const lines = {
    kind: 'lines' as const,
    positions,
    lineOffsets,
    sourceIds: harness.input('uint32', Uint32Array.of(101, 909))
  };
  const overflow = harness.output('uint32', 1);
  const read = await harness.run(
    new GPUNetworkNoding({
      lines,
      intersectionCapacity: 8,
      tolerance: harness.input('float32', Float32Array.of(0)),
      output: {pieces, nodes, edges, topology, status: {overflow}}
    }),
    read => {
      // The two length-4 roads cross at (2,0): four length-2 pieces, five distinct nodes.
      expect(read(pieces.status.count)).toEqual([4]);
      expect(read(pieces.sourceFeatureIds)).toEqual([
        101,
        101,
        909,
        909,
        ...new Array(4).fill(0xffffffff)
      ]);
      expect(read(pieces.sourcePartRows)).toEqual([0, 0, 1, 1, ...new Array(4).fill(0xffffffff)]);
      expect(read(pieces.sourceFeatureRows)).toEqual([
        0,
        0,
        1,
        1,
        ...new Array(4).fill(0xffffffff)
      ]);
      expect(read(nodes.status.count)).toEqual([5]);
      expect(read(topology.offsets)[8]).toBe(8);
      expect(read(edges.lengths).slice(0, 4)).toEqual([2, 2, 2, 2]);
      // Keep the same geometry capacities. Only line 0 remains live, with endpoints 3 units apart.
      harness.rewrite(positions, Float32Array.of(10, 0, 13, 0, 2, -2, 2, 2));
      harness.rewrite(lineOffsets, Uint32Array.of(0, 2, 2));
    }
  );
  expect(read(pieces.status.count)).toEqual([1]);
  expect(read(pieces.status.overflow)).toEqual([0]);
  expect(read(overflow)).toEqual([0]);
  expect(read(pieces.sourceFeatureIds)).toEqual([101, ...new Array(7).fill(0xffffffff)]);
  expect(read(pieces.sourcePartRows)).toEqual([0, ...new Array(7).fill(0xffffffff)]);
  expect(read(pieces.sourceFeatureRows)).toEqual([0, ...new Array(7).fill(0xffffffff)]);
  expect(read(pieces.geometry.lineOffsets)).toEqual([0, ...new Array(8).fill(2)]);
  expect(read(pieces.geometry.positions).slice(0, 4)).toEqual([10, 0, 13, 0]);
  expect(read(nodes.status.count)).toEqual([2]);
  expect(read(nodes.status.requiredCount)).toEqual([2]);
  expect(read(nodes.positions).slice(0, 4)).toEqual([10, 0, 13, 0]);
  expect(read(edges.fromNodes)).toEqual([0, ...new Array(7).fill(0xffffffff)]);
  expect(read(edges.toNodes)).toEqual([1, ...new Array(7).fill(0xffffffff)]);
  expect(read(edges.lengths)).toEqual([3, ...new Array(7).fill(0)]);
  expect(read(topology.offsets)).toEqual([0, 1, ...new Array(7).fill(2)]);
  expect(read(topology.neighbors)).toEqual([1, 0, ...new Array(14).fill(0xffffffff)]);
  expect(read(topology.edgeIds)).toEqual([0, 0, ...new Array(14).fill(0xffffffff)]);
  expect(read(topology.weights)).toEqual([3, 3, ...new Array(14).fill(NaN)]);
});

type NodingResult = {
  nodeCount: number;
  totalNodeCount: number;
  overflow: number;
  edgeCount: number;
  nodes: Point[];
  from: number[];
  to: number[];
  lengths: number[];
  offsets: number[];
  neighbors: number[];
  weights: number[];
  edgeIds: number[];
  costs?: number[];
};

async function runNoding(
  device: Device,
  lines: readonly (readonly Point[])[],
  options: {tolerance?: number; nodeCapacity?: number; source?: number} = {}
): Promise<NodingResult> {
  const graph = new GPUCommandGraph(device, {id: 'network-noding-test'});
  const buffers: Buffer[] = [];
  const arrays = flattenLines(lines);
  const input = (
    name: string,
    data: Float32Array | Uint32Array,
    format: 'float32x2' | 'uint32'
  ) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      name,
      buffer,
      format,
      format === 'uint32' ? data.length : data.length / 2
    ) as never;
  };
  const output = (
    name: string,
    length: number,
    format: 'uint32' | 'float32' | 'float32x2' = 'uint32'
  ) => {
    const buffer = createOutputBuffer(device, format === 'float32x2' ? length * 2 : length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length) as never};
  };
  const pieceCapacity = 64;
  const nodeCapacity = options.nodeCapacity ?? 64;
  const tolerance = output('tolerance', 1, 'float32');
  tolerance.buffer.write(new Float32Array([options.tolerance ?? 0]));
  const pieceLines = output('piece-lines', pieceCapacity);
  const pieceOffsets = output('piece-offsets', pieceCapacity + 1);
  const piecePositions = output('piece-positions', 512, 'float32x2');
  const pieceCount = output('piece-count', 1);
  const pieceOverflow = output('piece-overflow', 1);
  const nodePositions = output('node-positions', nodeCapacity, 'float32x2');
  const nodeCount = output('node-count', 1);
  const totalNodeCount = output('total-node-count', 1);
  const from = output('from', pieceCapacity);
  const to = output('to', pieceCapacity);
  const lengths = output('lengths', pieceCapacity, 'float32');
  const offsets = output('offsets', nodeCapacity + 1);
  const neighbors = output('neighbors', pieceCapacity * 2);
  const weights = output('weights', pieceCapacity * 2, 'float32');
  const edgeIds = output('edge-ids', pieceCapacity * 2);
  const overflow = output('overflow', 1);
  graph.add(
    new GPUNetworkNoding({
      lines: {
        kind: 'lines',
        positions: input('positions', arrays.positions, 'float32x2'),
        lineOffsets: input('line-offsets', arrays.lineOffsets, 'uint32')
      },
      intersectionCapacity: 256,
      tolerance: tolerance.view,
      output: {
        pieces: {
          geometry: {
            kind: 'lines',
            positions: piecePositions.view,
            lineOffsets: pieceOffsets.view
          },
          sourceFeatureRows: pieceLines.view,
          status: {count: pieceCount.view, overflow: pieceOverflow.view}
        },
        nodes: {
          positions: nodePositions.view,
          status: {
            count: nodeCount.view,
            requiredCount: totalNodeCount.view
          }
        },
        edges: {fromNodes: from.view, toNodes: to.view, lengths: lengths.view},
        topology: {
          offsets: offsets.view,
          neighbors: neighbors.view,
          weights: weights.view,
          edgeIds: edgeIds.view
        },
        status: {
          overflow: overflow.view
        }
      }
    })
  );
  let costs: ReturnType<typeof output> | undefined;
  if (options.source !== undefined) {
    // Prove the CSR routes: shortest path costs from one node.
    costs = output('costs', nodeCapacity, 'float32');
    const sources = output('sources', 1);
    sources.buffer.write(new Uint32Array([options.source]));
    graph.add(
      new GPUNetworkReachability({
        topology: {
          offsets: offsets.view,
          neighbors: neighbors.view,
          weights: weights.view
        },
        startNodes: sources.view,
        output: {costs: costs.view}
      })
    );
  }
  const compiled = graph.compile();
  submitGraph(device, compiled, undefined);
  const edgeCount = (await readUint32(pieceCount.buffer, 1))[0];
  const nodesTotal = (await readUint32(nodeCount.buffer, 1))[0];
  const positions = await readFloat32(nodePositions.buffer, nodeCapacity * 2);
  const result: NodingResult = {
    nodeCount: nodesTotal,
    totalNodeCount: (await readUint32(totalNodeCount.buffer, 1))[0],
    overflow: (await readUint32(overflow.buffer, 1))[0],
    edgeCount,
    nodes: Array.from(
      {length: nodesTotal},
      (_, node): Point => [positions[node * 2], positions[node * 2 + 1]]
    ),
    from: (await readUint32(from.buffer, edgeCount)).slice(0, edgeCount),
    to: (await readUint32(to.buffer, edgeCount)).slice(0, edgeCount),
    lengths: (await readFloat32(lengths.buffer, edgeCount)).slice(0, edgeCount),
    offsets: await readUint32(offsets.buffer, nodeCapacity + 1),
    neighbors: await readUint32(neighbors.buffer, edgeCount * 2),
    weights: await readFloat32(weights.buffer, edgeCount * 2),
    edgeIds: await readUint32(edgeIds.buffer, edgeCount * 2)
  };
  if (costs) {
    result.costs = await readFloat32(costs.buffer, nodeCapacity);
  }
  compiled.destroy();
  for (const buffer of buffers) {
    buffer.destroy();
  }
  return result;
}

const GRID: Point[][] = [
  // Two horizontal and two vertical roads crossing in a 2 x 2 grid, plus a dangling spur.
  [
    [0, 0],
    [10, 0]
  ],
  [
    [0, 10],
    [10, 10]
  ],
  [
    [0, -5],
    [0, 15]
  ],
  [
    [10, -5],
    [10, 15]
  ],
  [
    [10, 10],
    [20, 10]
  ]
];

it('GPUNetworkNoding#nodes a grid: node and edge counts and CSR symmetry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runNoding(device, GRID);
  // Nodes: 4 grid crossings, 4 road ends (0,-5) (0,15) (10,-5) (10,15), spur end (20,10).
  expect(result.nodeCount).toBe(9);
  expect(result.totalNodeCount).toBe(9);
  // Edges: each horizontal 1, each vertical 3, spur 1.
  expect(result.edgeCount).toBe(1 + 1 + 3 + 3 + 1);
  expect(result.overflow).toBe(0);
  expect(result.offsets[result.nodeCount]).toBe(result.edgeCount * 2);
  expect(result.offsets[63]).toBe(result.edgeCount * 2);
  // Degrees: crossings of (0,0) and (10,0): 3 edges at (10,0) (left, up, down), 3 at (0,0).
  const degree = (node: number) => result.offsets[node + 1] - result.offsets[node];
  const degrees = Array.from({length: result.nodeCount}, (_, node) => degree(node)).sort();
  expect(degrees).toEqual([1, 1, 1, 1, 1, 3, 3, 3, 4]);
  // Every entry has its mirror and the same weight.
  for (let node = 0; node < result.nodeCount; node++) {
    for (let entry = result.offsets[node]; entry < result.offsets[node + 1]; entry++) {
      const neighbor = result.neighbors[entry];
      const edge = result.edgeIds[entry];
      expect([result.from[edge], result.to[edge]].sort()).toEqual([node, neighbor].sort());
      expect(result.weights[entry]).toBeCloseTo(result.lengths[edge], 5);
    }
  }
  const total = result.lengths.reduce((sum, length) => sum + length, 0);
  // Input length: 10 + 10 + 20 + 20 + 10 = 70.
  expect(total).toBeCloseTo(70, 4);
});

it('GPUNetworkNoding#snaps nearby end points within the tolerance and routes over the result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A path of three roads whose joints are 0.04 apart.
  const lines: Point[][] = [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [10.04, 0.01],
      [20, 0]
    ],
    [
      [20.03, 0.0],
      [30, 0]
    ]
  ];
  const exact = await runNoding(device, lines, {tolerance: 0});
  expect(exact.nodeCount).toBe(6);
  const snapped = await runNoding(device, lines, {tolerance: 1, source: 0});
  expect(snapped.nodeCount).toBe(4);
  expect(snapped.edgeCount).toBe(3);
  const costs = (snapped.costs as number[]).slice(0, 4).sort((a, b) => a - b);
  expect(costs[0]).toBe(0);
  expect(costs[3]).toBeGreaterThan(29.9);
  expect(costs[3]).toBeLessThan(30.1);
  expect(costs.every(Number.isFinite)).toBe(true);
});

it('GPUNetworkNoding#reports node overflow and drops edges at nodes beyond the capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runNoding(device, GRID, {nodeCapacity: 5});
  expect(result.totalNodeCount).toBe(9);
  expect(result.nodeCount).toBe(5);
  expect(result.overflow).toBe(1);
  expect(result.offsets[5]).toBeLessThan(result.edgeCount * 2);
});

/**
 * Three disjoint roads in UTM coordinates (easting about 500 000 m, northing about 4.6e6 m). The
 * end of A and the start of B are 0.25 m apart; the start of A and the start of C share an easting
 * and are 10 m apart in northing. All values are exact in f32 (ulp 0.03125 m at the eastings,
 * 0.5 m at the northings).
 */
const UTM_LINES: Point[][] = [
  [
    [500000, 4600000],
    [500100, 4600000]
  ],
  [
    [500100.25, 4600000],
    [500100.25, 4600100]
  ],
  [
    [500000, 4600010],
    [499900, 4600010]
  ]
];

it('GPUNetworkNoding#snaps UTM-scale end points in exact cells relative to the end point origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // 0.5 m: origin (499900, 4600000); A's end and B's start both fall in x cell floor(200 / 0.5)
  // = floor(200.25 / 0.5) = 400 and y cell 0, so they share one node: 6 end points, 5 nodes.
  const snapped = await runNoding(device, UTM_LINES, {tolerance: 0.5});
  expect(snapped.edgeCount).toBe(3);
  expect(snapped.nodeCount).toBe(5);
  expect(snapped.overflow).toBe(0);
  // The shared node keeps one of the two end points as its position (the first in sort order).
  const gapEnds = snapped.nodes.filter(
    ([x, y]) => (x === 500100 || x === 500100.25) && y === 4600000
  );
  expect(gapEnds).toHaveLength(1);
  // Some node is used by two edges: the merged end of A and start of B.
  const nodeUses = [...snapped.from, ...snapped.to];
  expect(nodeUses.some(node => nodeUses.filter(other => other === node).length === 2)).toBe(true);
  // 1 mm: the 0.25 m gap and the 10 m northing gap stay separate. The former absolute f32 key
  // clamped 4.6e6 / 0.001 cells to 1e9, so every northing shared one key and A's start merged
  // with C's start.
  const exact = await runNoding(device, UTM_LINES, {tolerance: 0.001});
  expect(exact.nodeCount).toBe(6);
  expect(exact.overflow).toBe(0);
  // 0.01 mm: 200 m of eastings is 2e7 cells, beyond the 2^24 exact cells, so overflow is raised.
  const tooFine = await runNoding(device, UTM_LINES, {tolerance: 0.00001});
  expect(tooFine.overflow).toBe(1);
});

it('GPUNetworkNoding#lists an undirected self-loop once in the row of its node', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A road from (0,0) to (10,0), a closed ring that starts and ends at (10,0), and a short piece
  // far away whose two ends fall into one tolerance cell. The ring and the short piece are loops.
  const lines: Point[][] = [
    [
      [0, 0],
      [10, 0]
    ],
    [
      [10, 0],
      [20, 0],
      [20, 10],
      [10, 10],
      [10, 0]
    ],
    [
      [30, 30],
      [30.25, 30.125]
    ]
  ];
  const result = await runNoding(device, lines, {tolerance: 1});
  expect(result.overflow).toBe(0);
  expect(result.edgeCount).toBe(3);
  expect(result.nodeCount).toBe(3);
  const loops = result.from.filter((node, edge) => node === result.to[edge]).length;
  expect(loops).toBe(2);
  // Entries: two per ordinary edge and one per loop, as official GPUGraphAlgorithmsTopology,
  // GPUNetworkCoarsening and GPUNetworkSubgraphFilter count an undirected self-loop.
  expect(result.offsets[result.nodeCount]).toBe(2 * (result.edgeCount - loops) + loops);
  // The two slots the loops no longer use hold no entry: a missing key is 0xffffffff and a
  // missing float is NaN (the contributor contract's no-data rule).
  for (let entry = result.offsets[result.nodeCount]; entry < 2 * result.edgeCount; entry++) {
    expect(result.neighbors[entry]).toBe(0xffffffff);
    expect(result.edgeIds[entry]).toBe(0xffffffff);
    expect(Number.isNaN(result.weights[entry])).toBe(true);
  }
  for (let node = 0; node < result.nodeCount; node++) {
    const row = result.neighbors.slice(result.offsets[node], result.offsets[node + 1]);
    const [x, y] = result.nodes[node];
    if (x === 0 && y === 0) {
      // The road end: one entry, the junction.
      expect(row).toHaveLength(1);
      expect(row[0]).not.toBe(node);
    } else if (x === 10 && y === 0) {
      // The junction: the road and the ring once, with the ring's length 40 as its weight.
      expect(row).toHaveLength(2);
      expect(row.filter(neighbor => neighbor === node)).toHaveLength(1);
      const loopEntry = result.offsets[node] + row.indexOf(node);
      expect(result.weights[loopEntry]).toBeCloseTo(40, 4);
    } else {
      // The collapsed short piece: its own node, listed once.
      expect(row).toEqual([node]);
    }
  }
});
