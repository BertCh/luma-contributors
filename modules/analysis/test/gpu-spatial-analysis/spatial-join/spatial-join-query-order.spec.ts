// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getNearestNeighborNodes} from '../../../src/gpu-spatial-analysis/spatial-join/nearest-nodes';
import {getSpatialJoinProbeNodes} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-join-passes';
import {createOutputOracleFixture} from '../cell-topology/output-oracle-test-utils';
import {createVectorView, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import {HALF_OPEN_SCENES} from './half-open-fixtures';
import {createRandom, NO_FEATURE} from './spatial-join-oracle';
import {
  createClusteredQueryScene,
  createNeighborRun,
  createSegments
} from './spatial-join-query-order-fixtures';
import {
  createNearestJoinRun,
  createPolygonJoinRun,
  createSquareFeature
} from './spatial-join-sort-utils';

type Point = [number, number];

/** Clustered, uniform, NaN, infinite and duplicate points in one deterministic, shuffled set. */
function createMixedPoints(count: number, extent: number, seed: number): Point[] {
  const random = createRandom(seed);
  const centers = Array.from({length: 12}, () => [random() * extent, random() * extent]);
  const points: Point[] = [];
  for (let index = 0; index < count; index++) {
    const kind = index % 10;
    if (kind < 6) {
      const [cx, cy] = centers[Math.floor(random() * centers.length)];
      points.push([Math.fround(cx + (random() - 0.5) * 2), Math.fround(cy + (random() - 0.5) * 2)]);
    } else if (kind < 8) {
      points.push([Math.fround(random() * extent), Math.fround(random() * extent)]);
    } else if (kind === 8) {
      points.push(points.length > 0 ? [...points[points.length - 1]] : [1, 1]);
    } else {
      const special: Point[] = [
        [Number.NaN, 1],
        [2, Number.NaN],
        [Number.POSITIVE_INFINITY, 3],
        [-1e30, 5],
        [extent * 3, extent * 3]
      ];
      points.push(special[Math.floor(random() * special.length)]);
    }
  }
  return points;
}

for (const {name, neighborCount, maxDistance} of [
  {name: 'k = 1', neighborCount: 1, maxDistance: undefined},
  {name: 'k = 4', neighborCount: 4, maxDistance: undefined},
  {name: 'k = 1 with maxDistance', neighborCount: 1, maxDistance: 0.5},
  {name: 'k = 4 with maxDistance', neighborCount: 4, maxDistance: 1.5}
]) {
  it(`nearest neighbors are bitwise identical with querySort on and off (${name})`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const points = createMixedPoints(6000, 40, 101);
    const segments = createSegments(1500, 40, 102);
    const off = createNeighborRun(device, segments, points, {
      neighborCount,
      maxDistance,
      querySort: false
    });
    const on = createNeighborRun(device, segments, points, {
      neighborCount,
      maxDistance,
      querySort: true
    });
    const expected = await off.read();
    const actual = await on.read();
    off.destroy();
    on.destroy();
    expect(actual.overflow).toBe(expected.overflow);
    expect(actual.counts).toEqual(expected.counts);
    expect(actual.ids).toEqual(expected.ids);
    expect(actual.distanceBits).toEqual(expected.distanceBits);
    // Sanity: the scene has real matches, and NaN / infinite points match nothing.
    expect(expected.counts.some(count => count > 0)).toBe(true);
  }, 120000);
}

async function runBoundedPointNeighbors(
  device: Device,
  points: Point[],
  lengths: number[],
  querySort: boolean,
  scratchRows: number
) {
  const fixture = createOutputOracleFixture(device);
  let rowBase = 0;
  const chunks = lengths.map((length, chunkIndex) => {
    const view = fixture.input(
      `points-${chunkIndex}`,
      'float32x2',
      Float32Array.from(points.slice(rowBase, rowBase + length).flat())
    );
    rowBase += length;
    return view;
  });
  const starts = fixture.input('starts', 'float32x2', Float32Array.of(0, 0, 1, 0));
  const ends = fixture.input('ends', 'float32x2', Float32Array.of(0, 2, 1, 2));
  const neighborIds = fixture.output('ids', 'uint32', points.length * 2);
  const neighborDistances = fixture.output('distances', 'float32', points.length * 2);
  const neighborCounts = fixture.output('counts', 'uint32', points.length);
  const neighborFootPoints = fixture.output('feet', 'float32x2', points.length * 2);
  const neighborQueryPoints = fixture.output('query-feet', 'float32x2', points.length * 2);
  const neighborSegmentIndices = fixture.output('segment-ids', 'uint32', points.length * 2);
  const overflow = fixture.output('overflow', 'uint32', 1);
  const {nodes} = getNearestNeighborNodes(fixture.graph, {
    id: 'bounded-point-order',
    operation: 'GPUNearestFeatureJoin',
    queries: {kind: 'points', points: createVectorView('points', 'float32x2', chunks)},
    queryCount: points.length,
    features: {kind: 'segments', starts, ends},
    featureCount: 2,
    neighborCount: 2,
    capacity: 2,
    leafCapacity: 2,
    spatialSort: false,
    querySort,
    scratchChunkQueryCount: scratchRows,
    neighborIds,
    neighborDistances,
    neighborCounts,
    neighborFootPoints,
    neighborQueryPoints,
    neighborSegmentIndices,
    overflow
  });
  const orderIds = nodes
    .map(node => node.id)
    .filter(id => /-query-(keys|hilbert-sort|chunk)/.test(id));
  fixture.graph.add(nodes);
  const compiled = fixture.graph.compile();
  try {
    const words = await fixture.submitTwice(compiled, async () => ({
      ids: await fixture.read(neighborIds),
      distances: await fixture.readWords(neighborDistances),
      counts: await fixture.read(neighborCounts),
      feet: await fixture.readWords(neighborFootPoints),
      queryFeet: await fixture.readWords(neighborQueryPoints),
      segments: await fixture.read(neighborSegmentIndices),
      overflow: await fixture.read(overflow)
    }));
    return {words, orderIds};
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
}

it('singleton point chunks bypass nearest ordering even with bounded scratch and foot points', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const points of [
    [
      [0.25, 0.75],
      [0.25, 0.75]
    ],
    [
      [0.25, 0.75],
      [Number.NaN, 0.75]
    ]
  ] satisfies Point[][]) {
    const baseline = await runBoundedPointNeighbors(device, points, [1, 0, 1], false, 1);
    const sorted = await runBoundedPointNeighbors(device, points, [1, 0, 1], true, 1);
    expect(sorted.orderIds).toEqual([]);
    expect(sorted.words).toEqual(baseline.words);
    expect(sorted.words.counts).toEqual([2, Number.isNaN(points[1][0]) ? 0 : 2]);
  }
});

it('a single populated nearest chunk preserves output words through both radix scan sizes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const lengths of [[0, 513, 0], [4096], [4097], [300, ...Array(15).fill(0), 213]]) {
    const queryCount = lengths.reduce((sum, length) => sum + length, 0);
    const points: Point[] = Array.from({length: queryCount}, (_, row) =>
      row % 11 === 0 ? [Number.NaN, 1] : [(row % 3) / 2, (row % 5) / 2]
    );
    const baseline = await runBoundedPointNeighbors(device, points, lengths, false, 128);
    const sorted = await runBoundedPointNeighbors(device, points, lengths, true, 128);
    expect(sorted.words).toEqual(baseline.words);
    expect(sorted.words.counts[0]).toBe(0);
    expect(sorted.words.counts[1]).toBe(2);
    expect(sorted.orderIds.some(id => id.includes('-query-chunk-sort'))).toBe(
      lengths.filter(length => length > 0).length > 1
    );
  }
}, 120_000);

it('nearest-feature radius mode is bitwise identical with querySort on and off', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = createMixedPoints(6000, 40, 111);
  const segments = createSegments(1500, 40, 112);
  const options = {candidateCapacity: 200000, spatialSort: true};
  const features = {starts: segments.map(([start]) => start), ends: segments.map(([, end]) => end)};
  const off = createNearestJoinRun(device, features, points, 1, {...options, querySort: false});
  const on = createNearestJoinRun(device, features, points, 1, {...options, querySort: true});
  const expected = await off.readResult();
  const actual = await on.readResult();
  off.destroy();
  on.destroy();
  expect(expected.overflow).toBe(0);
  expect(actual).toEqual(expected);
}, 120000);

it('point-in-polygon is identical with querySort on and off, including half-open boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // 300 unit squares (one cell gap) with mixed points, plus the half-open scene's boundary points
  // appended so shared edges and vertices are probed in a shuffled order.
  const columns = 20;
  const features = Array.from({length: 300}, (_, index) =>
    createSquareFeature(index % columns, Math.floor(index / columns), 0.8)
  );
  const scene = HALF_OPEN_SCENES.squares;
  const squares = scene.features.length;
  const boundaryFeatures = [...scene.features, ...features.map(feature => shift(feature, 10, 10))];
  const points = [...createMixedPoints(6000, 20, 121), ...scene.points, ...scene.points];
  for (const boundaryRule of ['half-open', 'closed', 'open'] as const) {
    const options = {
      spatialSort: true,
      candidateCapacity: points.length * 4,
      boundaryRule
    };
    const off = createPolygonJoinRun(device, boundaryFeatures, points, {
      ...options,
      querySort: false
    });
    const on = createPolygonJoinRun(device, boundaryFeatures, points, {
      ...options,
      querySort: true
    });
    const expected = await off.readResult();
    const actual = await on.readResult();
    off.destroy();
    on.destroy();
    expect(expected.overflow).toBe(0);
    expect(actual).toEqual(expected);
    if (boundaryRule === 'half-open') {
      // The appended scene points keep their documented owners.
      const sceneStart = points.length - 2 * scene.points.length;
      for (const copy of [0, 1]) {
        scene.owners.forEach((owner, index) => {
          const id = actual.featureRows[sceneStart + copy * scene.points.length + index];
          expect(id === 0xffffffff ? null : id, `scene point ${index}`).toBe(owner);
        });
      }
    }
  }
  expect(squares).toBe(4);
}, 120000);

function shift(feature: number[][][][], dx: number, dy: number): number[][][][] {
  return feature.map(polygon => polygon.map(ring => ring.map(([x, y]) => [x + dx, y + dy])));
}

it('point-in-polygon candidate overflow drops the same pairs with querySort on and off', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = Array.from({length: 300}, (_, index) =>
    createSquareFeature(index % 20, Math.floor(index / 20), 0.8)
  );
  const points = createMixedPoints(6000, 20, 131);
  // A capacity far below the candidate count: slots follow the original row, so the same
  // leading rows keep their candidates in both modes.
  const options = {spatialSort: true, candidateCapacity: 500};
  const off = createPolygonJoinRun(device, features, points, {...options, querySort: false});
  const on = createPolygonJoinRun(device, features, points, {...options, querySort: true});
  const expected = await off.readResult();
  const actual = await on.readResult();
  off.destroy();
  on.destroy();
  expect(expected.overflow).toBe(1);
  expect(actual).toEqual(expected);
}, 120000);

async function expectPagedProbeChunkOrder(
  device: Device,
  points: Point[],
  chunkLengths: number[],
  candidateCapacity: number,
  pageLength: number
) {
  const fixture = createOutputOracleFixture(device);
  const {graph} = fixture;
  try {
    let rowBase = 0;
    const chunks = chunkLengths.map((length, chunkIndex) => {
      const chunk = fixture.input(
        `points-${chunkIndex}`,
        'float32x2',
        Float32Array.from(points.slice(rowBase, rowBase + length).flat())
      );
      rowBase += length;
      return chunk;
    });
    const orders = new Map<number, GraphDataView<'uint32'>>();
    graph.add(
      getSpatialJoinProbeNodes(graph, {
        id: 'paged-probe',
        operation: 'GPUPointInPolygonJoin',
        points: createVectorView('points', 'float32x2', chunks),
        bvh: {
          nodeMinima: fixture.input('node-minima', 'float32x2', new Float32Array(6)),
          nodeMaxima: fixture.input('node-maxima', 'float32x2', new Float32Array(6).fill(1)),
          leafIds: fixture.input('leaf-ids', 'uint32', Uint32Array.of(0, 1)),
          internalNodeCount: 1
        },
        featureCount: 2,
        candidateCapacity,
        page: {
          firstSlot: 0,
          length: pageLength,
          initialize: true,
          counts: fixture.output('page-counts', 'uint32', points.length),
          offsets: fixture.output('page-offsets', 'uint32', points.length),
          orders
        },
        state: fixture.output('state', 'uint32', 4),
        candidatePairs: fixture.output('candidate-pairs', 'uint32x2', pageLength),
        candidatePoints: fixture.output('candidate-points', 'float32x2', pageLength),
        pointRowScale: 1,
        pointRowOffset: 0,
        querySort: true
      })
    );
    const slices = [...orders].map(([chunkIndex, order]) => {
      const captured = fixture.output(`order-${chunkIndex}`, 'uint32', order.length);
      graph.add(
        createWGSLKernelNode(graph, {
          id: `read-order-${chunkIndex}`,
          operation: 'GPUPointInPolygonJoin',
          invocationCount: order.length,
          bindings: [
            {name: 'order', view: order, type: 'u32', access: 'read'},
            {name: 'captured', view: captured, type: 'u32', access: 'read_write'}
          ],
          body: 'captured[capturedOffset + index] = order[orderOffset + index];'
        })
      );
      return captured;
    });
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const actual = await Promise.all(slices.map(slice => fixture.read(slice)));
      let firstRow = 0;
      const expected = chunkLengths.flatMap(length => {
        const rows = Array.from({length}, (_, row) => firstRow + row);
        firstRow += length;
        return length > 0 ? [rows] : [];
      });
      expect(actual.map(slice => slice.sort((left, right) => left - right))).toEqual(expected);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}

it('narrowed probe regrouping preserves the candidate prefix across pages and uneven chunks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const features = [createSquareFeature(0, 0, 1), createSquareFeature(0, 0, 1)];
  const points: Point[] = Array.from({length: 501}, (_, row) => [(row % 11) / 12, (row % 9) / 10]);
  const options = {
    spatialSort: true,
    candidateCapacity: 625,
    candidateTileCapacity: 128,
    // Nonempty bases are 0, 240 and 300. Eight-bit truncation moves 300 (44) before 240.
    pointChunkLengths: [240, 0, 60, 201]
  };
  const off = createPolygonJoinRun(device, features, points, {...options, querySort: false});
  const on = createPolygonJoinRun(device, features, points, {...options, querySort: true});
  try {
    const expected = await off.readResult();
    expect(expected.overflow).toBe(1);
    expect(expected.featureRows[300]).not.toBe(NO_FEATURE);
    expect(expected.featureRows.at(-1)).toBe(NO_FEATURE);
    expect(await on.readResult()).toEqual(expected);
    await expectPagedProbeChunkOrder(
      device,
      points,
      options.pointChunkLengths,
      options.candidateCapacity,
      options.candidateTileCapacity
    );
  } finally {
    off.destroy();
    on.destroy();
  }
});

it('querySort preserves polygon and nearest joins on clustered points against 50k features', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The radix histograms still scan in two levels, and the PIP point scan still takes three.
  const {columns, squares, points} = createClusteredQueryScene(100_000);
  // This point from the full scene has exactly two segments within radius 2.
  const paddingProbeRow = points.length;
  points.push([224, 141.6800994873047]);
  const options = {spatialSort: true, candidateCapacity: points.length};
  const plainPolygons = createPolygonJoinRun(device, squares, points, {
    ...options,
    querySort: false
  });
  const sortedPolygons = createPolygonJoinRun(device, squares, points, {
    ...options,
    querySort: true
  });
  try {
    const expected = await plainPolygons.readResult();
    expect(await sortedPolygons.readResult()).toEqual(expected);
    expect(expected.overflow).toBe(0);
    expect(expected.featureRows.some(row => row !== NO_FEATURE)).toBe(true);
  } finally {
    plainPolygons.destroy();
    sortedPolygons.destroy();
  }

  const segments = createSegments(50_000, columns, 142);
  for (const neighborCount of [1, 4]) {
    const options = {neighborCount, maxDistance: 2};
    const plainNeighbors = createNeighborRun(device, segments, points, {
      ...options,
      querySort: false
    });
    const sortedNeighbors = createNeighborRun(device, segments, points, {
      ...options,
      querySort: true
    });
    try {
      const expected = await plainNeighbors.read();
      const actual = await sortedNeighbors.read();
      expect(actual).toEqual(expected);
      expect(actual.overflow).toBe(0);
      const firstSlot = paddingProbeRow * neighborCount;
      if (neighborCount === 1) {
        expect(actual.counts[paddingProbeRow]).toBe(1);
        expect(actual.ids[firstSlot]).toBe(39742);
      } else {
        expect(actual.counts[paddingProbeRow]).toBe(2);
        expect(actual.ids.slice(firstSlot, firstSlot + neighborCount)).toEqual([
          39742,
          26034,
          NO_FEATURE,
          NO_FEATURE
        ]);
        const missingDistanceBits = 0xbf800000; // float32 -1.0
        expect(actual.distanceBits.slice(firstSlot + 2, firstSlot + neighborCount)).toEqual([
          missingDistanceBits,
          missingDistanceBits
        ]);
      }
    } finally {
      plainNeighbors.destroy();
      sortedNeighbors.destroy();
    }
  }
}, 120000);
