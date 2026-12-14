// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  getDGGSCellBoundaryCapacity,
  GPUDGGSCellBoundary,
  GPUDGGSCellProjection,
  type DGGSCellBoundaryFamily
} from '@luma.gl/graph/gpu-dggs';
import {dggs} from '@luma.gl/shaders';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {cellToBoundary as a5CellToBoundary, cellToLonLat, lonLatToCell} from 'a5-js';
import {
  cellToBoundary as h3CellToBoundary,
  cellToLatLng,
  getPentagons,
  getRes0Cells,
  isValidCell,
  latLngToCell
} from 'h3-js';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_CELL_GEOMETRY_VERTEX_COUNTS,
  GPUCellGeometry,
  type GPUCellGeometryFamily
} from '../../../src/gpu-spatial-analysis/cell-indexing/index';
import {GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-cell-geometry';
import {
  h3ToBigInt,
  quadbinCellToTile,
  quadbinPointToCell
} from '../cell-aggregation/cell-aggregation-oracle';
import {createRandom} from '../cell-aggregation/cell-aggregation-points';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  geohashCellToBounds,
  geohashPointToCell,
  getAngularDistance,
  quadkeyCellToBounds,
  quadkeyCellToTile,
  quadkeyPointToCell,
  s2CellToBoundary,
  s2CellToCenter,
  s2CellToFaceIJ,
  s2CellFromFaceIJ,
  s2PointToCell,
  splitKey,
  webMercatorTileBounds,
  webMercatorTileCenter
} from './cell-indexing-oracle';
import {requireTestDevice} from '../../utils/require-test-device';

type LngLat = [number, number];
type Expected = {center: LngLat; boundary: LngLat[]};

/** Rectangle corners NW, NE, SE, SW from `[west, south, east, north]`. */
function getRectangle([west, south, east, north]: number[]): LngLat[] {
  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south]
  ];
}

/** CPU geometry of one key: the reference the GPU decoders are compared with. */
function getExpected(family: GPUCellGeometryFamily, key: bigint): Expected {
  switch (family) {
    case 'quadbin': {
      const {x, y, z} = quadbinCellToTile(key);
      return {
        center: webMercatorTileCenter(x, y, z),
        boundary: getRectangle(webMercatorTileBounds(x, y, z))
      };
    }
    case 'quadkey': {
      const {x, y, z} = quadkeyCellToTile(key);
      return {
        center: webMercatorTileCenter(x, y, z),
        boundary: getRectangle(quadkeyCellToBounds(key))
      };
    }
    case 'geohash': {
      const bounds = geohashCellToBounds(key);
      return {
        center: [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2],
        boundary: getRectangle(bounds)
      };
    }
    case 's2':
      return {center: s2CellToCenter(key), boundary: s2CellToBoundary(key)};
    case 'h3': {
      const cell = key.toString(16);
      const [latitude, longitude] = cellToLatLng(cell);
      return {
        center: [longitude, latitude],
        boundary: h3CellToBoundary(cell).map(([lat, lng]) => [lng, lat] as LngLat)
      };
    }
    case 'a5': {
      // The dggs decoder starts at the last a5-js vertex: it lists a5-js vertices (n-1, 0, 1, ...).
      const ring = a5CellToBoundary(key, {segments: 1, closedRing: false}) as LngLat[];
      return {
        center: cellToLonLat(key) as LngLat,
        boundary: [ring[ring.length - 1], ...ring.slice(0, -1)]
      };
    }
  }
}

type GeometryResult = {
  centers: number[];
  boundaries: number[];
  vertexCounts: number[];
};

/** One compiled `GPUCellGeometry` graph over a writable key buffer. */
function createGeometry(
  device: Device,
  family: GPUCellGeometryFamily,
  rows: number,
  options: {maximumVertexCount?: number; wordOrder?: 'little-endian' | 'high-low'} = {}
) {
  const maximumVertexCount = options.maximumVertexCount ?? getDefaultVertexStride(family);
  const cells = createInputBuffer(device, new Uint32Array(2 * rows));
  const centers = createOutputBuffer(device, 2 * rows);
  const boundaries = createOutputBuffer(device, 2 * rows * maximumVertexCount);
  const vertexCounts = createOutputBuffer(device, rows);
  const graph = new GPUCommandGraph(device, {id: `cell-geometry-${family}`});
  graph.add(
    new GPUCellGeometry({
      family,
      wordOrder: options.wordOrder,
      maximumVertexCount: options.maximumVertexCount,
      cells: importGraphBuffer(graph, 'cells', cells, 'uint32x2', rows),
      output: {
        centers: importGraphBuffer(graph, 'centers', centers, 'float32x2', rows),
        boundaries: importGraphBuffer(
          graph,
          'boundaries',
          boundaries,
          'float32x2',
          rows * maximumVertexCount
        ),
        vertexCounts: importGraphBuffer(graph, 'vertex-counts', vertexCounts, 'uint32', rows)
      }
    })
  );
  const compiled = graph.compile();
  const buffers: Buffer[] = [cells, centers, boundaries, vertexCounts];
  return {
    compiled,
    maximumVertexCount,
    async run(keys: bigint[]): Promise<GeometryResult> {
      const words = new Uint32Array(2 * rows);
      keys.forEach((key, row) => {
        const [low, high] = splitKey(key);
        const first = options.wordOrder === 'high-low' ? high : low;
        const second = options.wordOrder === 'high-low' ? low : high;
        words[2 * row] = first;
        words[2 * row + 1] = second;
      });
      cells.write(words);
      submitGraph(device, compiled, undefined);
      return {
        centers: await readFloat32(centers, 2 * rows),
        boundaries: await readFloat32(boundaries, 2 * rows * maximumVertexCount),
        vertexCounts: await readUint32(vertexCounts, rows)
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) {
        buffer.destroy();
      }
    }
  };
}

/** Reads the published fixed slots, including closure and repeated padding. */
async function runPublishedBoundary(
  device: Device,
  family: DGGSCellBoundaryFamily,
  keys: bigint[],
  wordOrder: 'little-endian' | 'high-low'
) {
  const rowCount = keys.length;
  const capacity = getDGGSCellBoundaryCapacity(family);
  const words = Uint32Array.from(
    keys.flatMap(key => {
      const [low, high] = splitKey(key);
      return wordOrder === 'high-low' ? [high, low] : [low, high];
    })
  );
  const cells = createInputBuffer(device, words);
  const vertices = createOutputBuffer(device, 2 * rowCount * capacity);
  const counts = createOutputBuffer(device, rowCount);
  try {
    // Nonzero sentinels expose skipped writes to invalid rows and unused slots.
    vertices.write(new Float32Array(2 * rowCount * capacity).fill(-1024));
    counts.write(new Uint32Array(rowCount).fill(0xffffffff));
    const graph = new GPUCommandGraph(device, {id: `published-boundary-${family}`});
    new GPUDGGSCellBoundary({
      family,
      wordOrder,
      cells: importGraphBuffer(graph, 'cells', cells, 'uint32x2', rowCount),
      vertices: importGraphBuffer(graph, 'vertices', vertices, 'float32x2', rowCount * capacity),
      counts: importGraphBuffer(graph, 'counts', counts, 'uint32', rowCount)
    }).addToGraph(graph);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      return {
        boundaries: await readFloat32(vertices, 2 * rowCount * capacity),
        vertexCounts: await readUint32(counts, rowCount)
      };
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [cells, vertices, counts]) {
      buffer.destroy();
    }
  }
}

function getRandomPoints(seed: number, count: number): LngLat[] {
  const random = createRandom(seed);
  const points: LngLat[] = [];
  for (let index = 0; index < count; index++) {
    points.push([
      Math.fround(random() * 360 - 180),
      Math.fround((Math.asin(random() * 1.9 - 0.95) * 180) / Math.PI)
    ]);
  }
  return points;
}

/** Largest vertex distance from the center in radians: the cell's angular size. */
function getCellSize({center, boundary}: Expected): number {
  return Math.max(...boundary.map(vertex => getAngularDistance(center, vertex)));
}

type Tolerance = {
  /** Absolute angular error floor in radians (f32 coordinates and WGSL trigonometry). */
  absolute: number;
  /** Fraction of the cell size. */
  relative: number;
};

type GeometryReport = {
  rows: number;
  maximumCenterError: number;
  maximumVertexError: number;
};

/** Runs `keys` and compares centers and boundaries with the CPU reference. */
async function expectGeometry(
  device: Device,
  family: GPUCellGeometryFamily,
  keys: bigint[],
  tolerance: Tolerance,
  label: string,
  options: {maximumVertexCount?: number} = {}
): Promise<GeometryReport> {
  const geometry = createGeometry(device, family, keys.length, options);
  const result = await geometry.run(keys);
  const stride = geometry.maximumVertexCount;
  const report: GeometryReport = {
    rows: keys.length,
    maximumCenterError: 0,
    maximumVertexError: 0
  };
  keys.forEach((key, row) => {
    const expected = getExpected(family, key);
    const size = getCellSize(expected);
    const allowed = tolerance.absolute + tolerance.relative * size;
    const center: LngLat = [result.centers[2 * row], result.centers[2 * row + 1]];
    const centerError = getAngularDistance(center, expected.center);
    report.maximumCenterError = Math.max(report.maximumCenterError, centerError / allowed);
    expect(centerError, `${label} center of ${key.toString(16)}`).toBeLessThanOrEqual(allowed);
    const count = result.vertexCounts[row];
    // Every key given here is valid, so every cell must have a boundary.
    expect(count, `${label} vertex count of ${key.toString(16)}`).toBeGreaterThan(0);
    expect(count, `${label} vertex count of ${key.toString(16)}`).toBe(expected.boundary.length);
    for (let vertex = 0; vertex < stride; vertex++) {
      const slot = 2 * (row * stride + vertex);
      if (vertex >= count) {
        expect(result.boundaries[slot]).toBe(0);
        expect(result.boundaries[slot + 1]).toBe(0);
        continue;
      }
      const error = getAngularDistance(
        [result.boundaries[slot], result.boundaries[slot + 1]],
        expected.boundary[vertex]
      );
      report.maximumVertexError = Math.max(report.maximumVertexError, error / allowed);
      expect(
        error,
        `${label} vertex ${vertex} of ${key.toString(16)}: got ${result.boundaries[slot]}, ${result.boundaries[slot + 1]} want ${expected.boundary[vertex]}`
      ).toBeLessThanOrEqual(allowed);
    }
  });
  geometry.destroy();
  return report;
}

it('GPUCellGeometry decodes Quadbin and quadkey tiles', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(1, 200);
  for (const resolution of [1, 4, 9, 14, 20, 24]) {
    const quadbinKeys = points.map(([lng, lat]) => quadbinPointToCell(lng, lat, resolution));
    await expectGeometry(
      device,
      'quadbin',
      quadbinKeys,
      {absolute: 3e-6, relative: 0.02},
      'quadbin'
    );
    const quadkeyKeys = points.map(([lng, lat]) => quadkeyPointToCell(lng, lat, resolution));
    await expectGeometry(
      device,
      'quadkey',
      quadkeyKeys,
      {absolute: 3e-6, relative: 0.02},
      'quadkey'
    );
  }
  // Zoom 26-29 tile columns exceed the f32 mantissa: only the center must stay in the tile.
  for (const zoom of [27, 29]) {
    await expectGeometry(
      device,
      'quadkey',
      points.map(([lng, lat]) => quadkeyPointToCell(lng, lat, zoom)),
      {absolute: 2e-6, relative: 1},
      'quadkey deep'
    );
  }
});

it('GPUCellGeometry decodes geohash bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(2, 200);
  for (const length of [1, 2, 4, 6, 8, 12]) {
    await expectGeometry(
      device,
      'geohash',
      points.map(([lng, lat]) => geohashPointToCell(lng, lat, length)),
      {absolute: 3e-6, relative: 0.02},
      'geohash'
    );
  }
});

it('GPUCellGeometry decodes S2 cells and agrees with the S2 Hilbert curve', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(3, 200);
  const reports: Record<number, GeometryReport> = {};
  for (const level of [0, 1, 2, 5, 9, 14, 18, 22]) {
    reports[level] = await expectGeometry(
      device,
      's2',
      points.map(([lng, lat]) => s2PointToCell(lng, lat, level)),
      {absolute: 3e-6, relative: 0.02},
      `s2 level ${level}`
    );
  }
  // f32 face coordinates cannot place levels 23-30; the cell must still contain its center
  // within the f32 error.
  for (const level of [26, 30]) {
    await expectGeometry(
      device,
      's2',
      points.map(([lng, lat]) => s2PointToCell(lng, lat, level)),
      {absolute: 3e-6, relative: 1},
      `s2 level ${level}`
    );
  }
  expect(reports[14].rows).toBe(200);
});

it('dggs S2 decode agrees with the S2 oracle on face, level and (i, j) at every level', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Random leaf cells from the integer oracle, truncated to every level 0..30.
  const random = createRandom(77);
  const keys: bigint[] = [];
  for (let index = 0; index < 4000; index++) {
    const level = index % 31;
    keys.push(
      s2CellFromFaceIJ(
        Math.floor(random() * 6),
        Math.floor(random() * 2 ** 30),
        Math.floor(random() * 2 ** 30),
        level
      )
    );
  }
  const rows = keys.length;
  const cells = createInputBuffer(device, new Uint32Array(2 * rows));
  const decoded = createOutputBuffer(device, 4 * rows);
  const graph = new GPUCommandGraph(device, {id: 'dggs-s2-decode'});
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'dggs-s2-decode-kernel',
      operation: 'DggsS2Decode',
      bindings: [
        {
          name: 'cells',
          view: importGraphBuffer(graph, 'cells', cells, 'uint32x2', rows),
          type: 'u32',
          access: 'read'
        },
        {
          name: 'decoded',
          view: importGraphBuffer(graph, 'decoded', decoded, 'uint32', rows * 4),
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: rows,
      declarations: dggs.source,
      body: `let key = vec2u(cells[cellsOffset + 2u * index + 1u], cells[cellsOffset + 2u * index]);
  let ij = dggs_s2_get_ij(key);
  decoded[decodedOffset + 4u * index] = dggs_s2_get_face(key);
  decoded[decodedOffset + 4u * index + 1u] = dggs_s2_get_level(key);
  decoded[decodedOffset + 4u * index + 2u] = ij.x;
  decoded[decodedOffset + 4u * index + 3u] = ij.y;`
    })
  );
  const compiled = graph.compile();
  cells.write(Uint32Array.from(keys.flatMap(key => splitKey(key))));
  submitGraph(device, compiled, undefined);
  const words = await readUint32(decoded, 4 * rows);
  let disagreements = 0;
  keys.forEach((key, row) => {
    const expected = s2CellToFaceIJ(key);
    const actual = words.slice(4 * row, 4 * row + 4);
    if (
      actual[0] !== expected.face ||
      actual[1] !== expected.level ||
      actual[2] !== expected.i ||
      actual[3] !== expected.j
    ) {
      disagreements++;
    }
  });
  expect(disagreements).toBe(0);
  compiled.destroy();
  cells.destroy();
  decoded.destroy();
});

function getDefaultVertexStride(family: GPUCellGeometryFamily): number {
  return family === 'h3'
    ? GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT
    : GPU_CELL_GEOMETRY_VERTEX_COUNTS[family];
}

it('GPUCellGeometry decodes H3 centers and hexagon boundaries like h3-js', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(4, 200);
  const tolerance = {absolute: 3e-6, relative: 0.02};
  // The default stride holds every H3 boundary, including distortion vertices.
  for (const resolution of [0, 1, 2, 3, 5, 8, 11, 14, 15]) {
    const keys = points.map(([lng, lat]) => h3ToBigInt(latLngToCell(lat, lng, resolution)));
    await expectGeometry(device, 'h3', keys, tolerance, `h3 ${resolution}`);
  }
  // Every pentagon at every resolution (5 or 10 vertices) and every base cell.
  const pentagons: bigint[] = [];
  for (let resolution = 0; resolution <= 15; resolution++) {
    pentagons.push(...getPentagons(resolution).map(h3ToBigInt));
  }
  await expectGeometry(device, 'h3', pentagons, tolerance, 'h3 pentagons');
  const base = getRes0Cells().map(h3ToBigInt);
  await expectGeometry(device, 'h3', base, tolerance, 'h3 base cells');
});

it('stores all ten vertices by default and clips only when H3 stride six is explicit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pentagon = 0x830800fffffffffn;
  const defaultGeometry = createGeometry(device, 'h3', 1);
  const shortGeometry = createGeometry(device, 'h3', 1, {maximumVertexCount: 6});
  try {
    const full = await defaultGeometry.run([pentagon]);
    const clipped = await shortGeometry.run([pentagon]);
    expect(full.vertexCounts).toEqual([10]);
    expect(clipped.vertexCounts).toEqual([6]);
    expect(clipped.boundaries).toEqual(full.boundaries.slice(0, 12));
  } finally {
    defaultGeometry.destroy();
    shortGeometry.destroy();
  }
});

it('GPUCellGeometry keeps a narrow H3 ring on the east side of the antimeridian', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const key = h3ToBigInt(latLngToCell(-79.4800033569336, 179.99996948242188, 15));
  expect(key).toBe(0x8ff3ae556185a8en);
  const {boundary: expected} = getExpected('h3', key);
  const geometry = createGeometry(device, 'h3', 1);
  try {
    const {boundaries, vertexCounts} = await geometry.run([key]);
    expect(vertexCounts).toEqual([expected.length]);
    expected.forEach((reference, vertex) => {
      const point = boundaries.slice(2 * vertex, 2 * vertex + 2);
      // Applications write these longitudes directly to GeoJSON. Angular distance alone equates
      // -180 and +180 and would miss the nearly 360-degree edges between them.
      expect(reference[0]).toBeGreaterThan(0);
      expect(point[0], `raw longitude at vertex ${vertex}`).toBeGreaterThan(0);
      expect(getAngularDistance(point, reference)).toBeLessThanOrEqual(3e-6);
    });
  } finally {
    geometry.destroy();
  }
});

it('GPUCellGeometry decodes A5 cells like a5-js', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(5, 100);
  for (const resolution of [2, 5, 10, 16]) {
    await expectGeometry(
      device,
      'a5',
      points.map(point => lonLatToCell(point as never, resolution)),
      {absolute: 3e-6, relative: 0.02},
      `a5 ${resolution}`
    );
  }
});

const BOUNDARY_COMPARISON_CASES = [
  {
    family: 'h3',
    keys: [
      0x820807fffffffffn, // Class II pentagon.
      0x830800fffffffffn, // Class III pentagon.
      0x830802fffffffffn, // Class III hexagon crossing an icosahedron edge.
      0x830326fffffffffn, // Contains the north pole.
      0n,
      0xffffffffffffffffn
    ],
    counts: [5, 10, 7, 6, 0, 0]
  },
  {
    family: 's2',
    keys: [s2PointToCell(10, 50, 12), s2CellFromFaceIJ(2, 0, 0, 1), 0n, 0xffffffffffffffffn],
    counts: [4, 4, 0, 0]
  },
  {
    family: 'a5',
    keys: [
      lonLatToCell([179.99, 15] as never, 0),
      lonLatToCell([42, 89.99] as never, 1),
      lonLatToCell([-179.99, 15] as never, 16),
      0n
    ],
    counts: [5, 3, 5, 0]
  },
  {
    family: 'quadkey',
    keys: [quadkeyPointToCell(10, 50, 8), quadkeyPointToCell(42, 85, 29), 0n, (1n << 58n) | 4n],
    counts: [4, 4, 0, 0]
  },
  {
    family: 'geohash',
    keys: [
      geohashPointToCell(10, 50, 6),
      geohashPointToCell(42, 89.99, 12),
      0n,
      (1n << 60n) | 32n,
      13n << 60n
    ],
    counts: [4, 4, 0, 0, 0]
  },
  {
    family: 'quadbin',
    keys: [quadbinPointToCell(10, 50, 8), quadbinPointToCell(42, 85, 26), 0n, 1n],
    counts: [4, 4, 0, 0]
  }
] satisfies {family: GPUCellGeometryFamily; keys: bigint[]; counts: number[]}[];

it.each(
  BOUNDARY_COMPARISON_CASES.flatMap(row =>
    (['high-low', 'little-endian'] as const).map(wordOrder => ({...row, wordOrder}))
  )
)('GPUCellGeometry preserves open, padded and clamped $family boundary rows ($wordOrder)', async ({
  family,
  keys,
  counts,
  wordOrder
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fullStride = GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT;
  const shortStride = GPU_CELL_GEOMETRY_VERTEX_COUNTS[family];
  const fullGeometry = createGeometry(device, family, keys.length, {
    maximumVertexCount: fullStride,
    wordOrder
  });
  const shortGeometry = createGeometry(device, family, keys.length, {
    maximumVertexCount: shortStride,
    wordOrder
  });
  try {
    const full = await fullGeometry.run(keys);
    const short = await shortGeometry.run(keys);
    expect(full.vertexCounts).toEqual(counts);
    expect(short.vertexCounts).toEqual(counts.map(count => Math.min(count, shortStride)));
    for (const [row, count] of counts.entries()) {
      const fullStart = 2 * row * fullStride;
      const shortStart = 2 * row * shortStride;
      expect(full.boundaries.slice(fullStart + 2 * count, fullStart + 2 * fullStride)).toEqual(
        Array(2 * (fullStride - count)).fill(0)
      );
      expect(short.boundaries.slice(shortStart, shortStart + 2 * shortStride)).toEqual(
        full.boundaries.slice(fullStart, fullStart + 2 * shortStride)
      );
      if (count > 0) {
        const {boundary} = getExpected(family, keys[row]);
        expect(boundary).toHaveLength(count);
        for (const [vertex, expected] of boundary.entries()) {
          const slot = fullStart + 2 * vertex;
          expect(
            getAngularDistance(full.boundaries.slice(slot, slot + 2), expected),
            `${family} ${keys[row].toString(16)} vertex ${vertex} versus CPU reference`
          ).toBeLessThanOrEqual(3e-6);
        }
      }
    }

    if (family === 'quadbin') {
      return;
    }
    const published = await runPublishedBoundary(device, family, keys, wordOrder);
    const capacity = getDGGSCellBoundaryCapacity(family);
    expect(published.vertexCounts).toEqual(counts.map(count => (count === 0 ? 0 : count + 1)));
    for (const [row, count] of counts.entries()) {
      const publishedStart = 2 * row * capacity;
      const publishedRow = published.boundaries.slice(
        publishedStart,
        publishedStart + 2 * capacity
      );
      const first = publishedRow.slice(0, 2);
      for (let vertex = count; vertex < capacity; vertex++) {
        expect(publishedRow.slice(2 * vertex, 2 * vertex + 2)).toEqual(count ? first : [0, 0]);
      }
      const localStart = 2 * row * fullStride;
      const localOpen = full.boundaries.slice(localStart, localStart + 2 * count);
      if (family === 'h3') {
        // Compare H3 vertex order and position within the f32 angular error floor.
        for (let vertex = 0; vertex < count; vertex++) {
          const component = 2 * vertex;
          expect(
            getAngularDistance(
              localOpen.slice(component, component + 2),
              publishedRow.slice(component, component + 2)
            ),
            `H3 ${keys[row].toString(16)} vertex ${vertex}`
          ).toBeLessThanOrEqual(3e-6);
        }
      } else if (family === 's2' && row === 1) {
        // The third corner is at the north pole. The fourth is (-0, 1, 1) on face 2.
        // The Apple GPU in ../../utils/wgsl-guarded-atan2.spec.ts returned -pi/2 for atan2(1, -0).
        expect(first).toEqual(localOpen.slice(0, 2));
        expect(localOpen[4]).toBe(0);
        expect(localOpen[5]).toBeCloseTo(90, 4);
        expect(localOpen[6]).toBe(90);
        expect(localOpen[7]).toBeCloseTo(45, 4);
        expect(Math.abs(publishedRow[6])).toBeCloseTo(90, 4);
        expect(publishedRow[7]).toBeCloseTo(45, 4);
      } else {
        expect(publishedRow.slice(0, 2 * count)).toEqual(localOpen);
      }
    }
  } finally {
    shortGeometry.destroy();
    fullGeometry.destroy();
  }
});

it('GPUCellGeometry clears reused H3 boundary slots and counts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumVertexCount = GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT;
  const geometry = createGeometry(device, 'h3', 1, {maximumVertexCount});
  const classIIIPentagon = 0x830800fffffffffn;
  try {
    const full = await geometry.run([classIIIPentagon]);
    expect(full.vertexCounts).toEqual([10]);
    expect(
      full.boundaries.every(coordinate => Number.isFinite(coordinate) && coordinate !== 0)
    ).toBe(true);

    const invalid = await geometry.run([0n]);
    expect(invalid.vertexCounts).toEqual([0]);
    expect(invalid.boundaries).toEqual(Array(2 * maximumVertexCount).fill(0));

    expect(await geometry.run([classIIIPentagon])).toEqual(full);
    const short = await geometry.run([0x820807fffffffffn]);
    expect(short.vertexCounts).toEqual([5]);
    expect(short.boundaries.slice(10)).toEqual(Array(10).fill(0));
  } finally {
    geometry.destroy();
  }
});

it('GPUCellGeometry marks invalid keys, pads boundaries and honors word order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const quadbin = quadbinPointToCell(10, 50, 8);
  const keys = [0n, 1n, quadbin, 0xffffffffffffffffn];
  for (const wordOrder of ['little-endian', 'high-low'] as const) {
    const geometry = createGeometry(device, 'quadbin', keys.length, {
      maximumVertexCount: 6,
      wordOrder
    });
    const result = await geometry.run(keys);
    expect(result.vertexCounts).toEqual([0, 0, 4, 0]);
    for (const row of [0, 1, 3]) {
      expect(Number.isNaN(result.centers[2 * row])).toBe(true);
      expect(Number.isNaN(result.centers[2 * row + 1])).toBe(true);
    }
    const expected = getExpected('quadbin', quadbin);
    expect(result.centers[4]).toBeCloseTo(expected.center[0], 3);
    expect(result.centers[5]).toBeCloseTo(expected.center[1], 3);
    // Slots 4 and 5 of the valid row are padding.
    const base = 2 * 2 * 6;
    expect(Array.from(result.boundaries.slice(base + 8, base + 12))).toEqual([0, 0, 0, 0]);
    geometry.destroy();
  }
});

it('GPUCellGeometry follows per-frame keys without recompiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = createGeometry(device, 'geohash', 4);
  const compiled = geometry.compiled;
  const seen = new Set<number>();
  for (const seed of [1, 2, 3, 1]) {
    const keys = getRandomPoints(seed, 4).map(([lng, lat]) => geohashPointToCell(lng, lat, 6));
    const result = await geometry.run(keys);
    for (const [row, key] of keys.entries()) {
      const expected = getExpected('geohash', key);
      expect(result.centers[2 * row]).toBeCloseTo(expected.center[0], 3);
      expect(result.centers[2 * row + 1]).toBeCloseTo(expected.center[1], 3);
    }
    seen.add(result.centers[0]);
    expect(geometry.compiled).toBe(compiled);
  }
  expect(seen.size).toBeGreaterThan(2);
  geometry.destroy();
});

// Math review luma-official-09: `output.validity` follows published `GPUDGGSCellProjection`
// (uint32, nonzero is valid). The existing outputs keep their values: an invalid cell still gets
// a NaN centre here, where the official class writes zeros.
it('GPUCellGeometry writes validity and agrees with official GPUDGGSCellProjection on H3 and A5', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = getRandomPoints(9, 60);
  // Keys that are not cells. For H3 the reference is h3-js `isValidCell`. The A5 bit layout
  // accepts most 64-bit patterns, so only the zero key is known to be invalid there.
  const invalidKeysByFamily = {
    h3: [0n, 0xffffffffffffffffn, quadbinPointToCell(10, 50, 8), 1n],
    a5: [0n]
  };
  for (const key of invalidKeysByFamily.h3) {
    expect(isValidCell(key.toString(16))).toBe(false);
  }
  const families = {
    h3: [0, 4, 9, 15].flatMap(resolution =>
      points.map(([lng, lat]) => h3ToBigInt(latLngToCell(lat, lng, resolution)))
    ),
    a5: [0, 1, 6, 12].flatMap(resolution =>
      points.map(point => lonLatToCell(point as never, resolution))
    )
  };
  for (const family of ['h3', 'a5'] as const) {
    // Invalid keys are interleaved so a row offset mistake cannot hide.
    const invalidKeys = invalidKeysByFamily[family];
    const keys = families[family].flatMap((key, row) =>
      row % 16 === 0 ? [invalidKeys[(row / 16) % invalidKeys.length], key] : [key]
    );
    const rows = keys.length;
    const words = new Uint32Array(2 * rows);
    keys.forEach((key, row) => {
      [words[2 * row], words[2 * row + 1]] = splitKey(key);
    });
    const cells = createInputBuffer(device, words);
    const centers = createOutputBuffer(device, 2 * rows);
    const validity = createOutputBuffer(device, rows);
    const officialCenters = createOutputBuffer(device, 2 * rows);
    const officialValidity = createOutputBuffer(device, rows);
    const graph = new GPUCommandGraph(device, {id: `cell-geometry-validity-${family}`});
    const cellsView = importGraphBuffer(graph, 'cells', cells, 'uint32x2', rows);
    graph.add(
      new GPUCellGeometry({
        family,
        cells: cellsView,
        output: {
          centers: importGraphBuffer(graph, 'centers', centers, 'float32x2', rows),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', rows)
        }
      })
    );
    new GPUDGGSCellProjection({
      family,
      cells: cellsView,
      output: importGraphBuffer(graph, 'official-centers', officialCenters, 'float32x2', rows),
      validity: importGraphBuffer(graph, 'official-validity', officialValidity, 'uint32', rows)
    }).addToGraph(graph);
    const compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const localCenters = await readFloat32(centers, 2 * rows);
    const localValidity = await readUint32(validity, rows);
    const publishedCenters = await readFloat32(officialCenters, 2 * rows);
    const publishedValidity = await readUint32(officialValidity, rows);
    // The interleaved invalid keys, by construction.
    const expectedValidity = keys.map(key => (invalidKeys.includes(key) ? 0 : 1));
    expect(expectedValidity.filter(flag => flag === 0).length).toBeGreaterThan(5);
    expect(Array.from(localValidity), `${family} validity`).toEqual(expectedValidity);
    expect(Array.from(publishedValidity), `${family} official validity`).toEqual(expectedValidity);
    for (let row = 0; row < rows; row++) {
      for (let component = 0; component < 2; component++) {
        const local = localCenters[2 * row + component];
        const published = publishedCenters[2 * row + component];
        if (expectedValidity[row] === 1) {
          // Same published shader function in both kernels: bit-identical centres.
          expect(Object.is(local, published), `${family} row ${row} centre`).toBe(true);
        } else {
          expect(Number.isNaN(local), `${family} row ${row} invalid centre`).toBe(true);
          expect(published, `${family} row ${row} official invalid centre`).toBe(0);
        }
      }
    }
    compiled.destroy();
    for (const buffer of [cells, centers, validity, officialCenters, officialValidity]) {
      buffer.destroy();
    }
  }
});

it('GPUCellGeometry validity is 1 exactly on the rows with a geometry, for every family', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const validKeys: Record<GPUCellGeometryFamily, bigint> = {
    quadbin: quadbinPointToCell(10, 50, 8),
    quadkey: quadkeyPointToCell(10, 50, 8),
    geohash: geohashPointToCell(10, 50, 6),
    s2: s2PointToCell(10, 50, 12),
    h3: h3ToBigInt(latLngToCell(50, 10, 7)),
    a5: lonLatToCell([10, 50] as never, 7)
  };
  for (const family of Object.keys(validKeys) as GPUCellGeometryFamily[]) {
    // The all-ones key is not a cell of any family except A5, whose bit layout accepts it.
    const secondInvalidKey = family === 'a5' ? 0n : 0xffffffffffffffffn;
    const keys = [0n, validKeys[family], secondInvalidKey, validKeys[family]];
    const rows = keys.length;
    const words = new Uint32Array(2 * rows);
    keys.forEach((key, row) => {
      [words[2 * row], words[2 * row + 1]] = splitKey(key);
    });
    const stride = getDefaultVertexStride(family);
    const cells = createInputBuffer(device, words);
    const boundaries = createOutputBuffer(device, 2 * rows * stride);
    const vertexCounts = createOutputBuffer(device, rows);
    const validity = createOutputBuffer(device, rows);
    const graph = new GPUCommandGraph(device, {id: `cell-geometry-validity-all-${family}`});
    graph.add(
      new GPUCellGeometry({
        family,
        cells: importGraphBuffer(graph, 'cells', cells, 'uint32x2', rows),
        output: {
          boundaries: importGraphBuffer(
            graph,
            'boundaries',
            boundaries,
            'float32x2',
            rows * stride
          ),
          vertexCounts: importGraphBuffer(graph, 'vertex-counts', vertexCounts, 'uint32', rows),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', rows)
        }
      })
    );
    const compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(validity, rows), family).toEqual([0, 1, 0, 1]);
    const counts = await readUint32(vertexCounts, rows);
    expect(
      counts.map(count => (count > 0 ? 1 : 0)),
      `${family} vertex counts`
    ).toEqual([0, 1, 0, 1]);
    compiled.destroy();
    for (const buffer of [cells, boundaries, vertexCounts, validity]) {
      buffer.destroy();
    }
  }
});
