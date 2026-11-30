// luma.gl
// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright 2016-2024 Uber Technologies, Inc.

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {dggs, fp64} from '@luma.gl/shaders';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  cellToBoundary,
  cellToChildren,
  getHexagonEdgeLengthAvg,
  getPentagons,
  getRes0Cells,
  gridDisk,
  latLngToCell
} from 'h3-js';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {H3_BOUNDARY_WGSL} from '../../../src/gpu-spatial-analysis/cell-indexing/h3-boundary-wgsl';
import {CELL_MEASURES_FP64_WGSL} from '../../../src/gpu-spatial-analysis/cell-indexing/cell-measures-fp64-wgsl';
import {H3_MEASURES_FP64_WGSL} from '../../../src/gpu-spatial-analysis/cell-indexing/h3-measures-fp64-wgsl';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {h3ToBigInt, splitCellKey} from '../cell-aggregation/cell-aggregation-oracle';
import {createRandom} from '../cell-aggregation/cell-aggregation-points';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getFloatWords, runWGSLModuleKernel} from '../../utils/wgsl-module-harness';

const CAPACITY = 8192;
const MAXIMUM_VERTICES = 10;
/** Absolute vertex tolerance in degrees (f32 longitude rounding plus GPU trig error). */
const MAXIMUM_DEGREE_ERROR = 3e-5;

type BoundaryRunner = {
  /** Runs `cellIndexH3GetBoundary` for each cell (h3-js hex strings). */
  run(cells: string[]): Promise<{counts: number[]; points: Float32Array; offsets: number[]}>;
  destroy(): void;
};

/** Compiles one reusable kernel that decodes up to CAPACITY H3 boundaries. */
function createRunner(
  device: Device,
  source = H3_BOUNDARY_WGSL,
  usesDoubleSingle = false,
  boundaryFunction = 'cellIndexH3GetBoundary'
): BoundaryRunner {
  const cells = createInputBuffer(device, new Uint32Array(2 * CAPACITY));
  const counts = createOutputBuffer(device, CAPACITY * 7);
  const points = createOutputBuffer(device, CAPACITY * MAXIMUM_VERTICES * 2);
  const graph = new GPUCommandGraph(device, {id: 'h3-boundary-graph'});
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'h3-boundary-kernel',
      operation: 'H3Boundary',
      bindings: [
        {
          name: 'cells',
          view: importGraphBuffer(graph, 'cells', cells, 'uint32x2', CAPACITY),
          type: 'u32',
          access: 'read'
        },
        {
          name: 'counts',
          view: importGraphBuffer(graph, 'counts', counts, 'uint32', CAPACITY * 7),
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'points',
          view: importGraphBuffer(
            graph,
            'points',
            points,
            'float32x2',
            CAPACITY * MAXIMUM_VERTICES
          ),
          type: 'f32',
          access: 'read_write'
        }
      ],
      invocationCount: CAPACITY,
      declarations: `${dggs.source}\n${usesDoubleSingle ? CELL_MEASURES_FP64_WGSL : ''}\n${source}`,
      modules: usesDoubleSingle ? [fp64] : undefined,
      body: `let cell = vec2u(cells[cellsOffset + 2u * index + 1u], cells[cellsOffset + 2u * index]);
  let boundary = ${boundaryFunction}(cell);
  counts[countsOffset + index * 7u] = boundary.count;
  for (var vertex = 0u; vertex < 6u; vertex++) {
    counts[countsOffset + index * 7u + vertex + 1u] = boundary.vertexOffsets[vertex];
  }
  for (var vertex = 0u; vertex < ${MAXIMUM_VERTICES}u; vertex++) {
    var point = vec2f(0.0);
    if (vertex < boundary.count) {
      point = boundary.points[vertex];
    }
    let slot = 2u * (index * ${MAXIMUM_VERTICES}u + vertex);
    points[pointsOffset + slot] = point.x;
    points[pointsOffset + slot + 1u] = point.y;
  }`
    })
  );
  const compiled = graph.compile();
  return {
    async run(cellStrings) {
      const result = {
        counts: [] as number[],
        points: new Float32Array(cellStrings.length * MAXIMUM_VERTICES * 2),
        offsets: [] as number[]
      };
      const resultPointWords = new Uint32Array(result.points.buffer);
      for (let start = 0; start < cellStrings.length; start += CAPACITY) {
        const batch = cellStrings.slice(start, start + CAPACITY);
        const words = new Uint32Array(2 * CAPACITY);
        batch.forEach((cell, row) => words.set(splitCellKey(h3ToBigInt(cell)), 2 * row));
        cells.write(words);
        submitGraph(device, compiled, undefined);
        const countBytes = await counts.readAsync();
        const pointBytes = await points.readAsync();
        const countWords = new Uint32Array(
          countBytes.buffer,
          countBytes.byteOffset,
          batch.length * 7
        );
        const pointWords = new Uint32Array(
          pointBytes.buffer,
          pointBytes.byteOffset,
          batch.length * MAXIMUM_VERTICES * 2
        );
        countWords.forEach((word, offset) =>
          (offset % 7 === 0 ? result.counts : result.offsets).push(word)
        );
        resultPointWords.set(pointWords, start * MAXIMUM_VERTICES * 2);
      }
      return result;
    },
    destroy() {
      compiled.destroy();
      cells.destroy();
      counts.destroy();
      points.destroy();
    }
  };
}

/** Planar-corrected angular distance in degrees, wrapping longitude across the antimeridian. */
function getDegreeError(
  longitude: number,
  latitude: number,
  expectedLongitude: number,
  expectedLatitude: number
): number {
  let deltaLongitude = Math.abs(longitude - expectedLongitude);
  deltaLongitude = Math.min(deltaLongitude, 360 - deltaLongitude);
  const scale = Math.cos((expectedLatitude * Math.PI) / 180);
  return Math.hypot(deltaLongitude * scale, latitude - expectedLatitude);
}

/** Per-resolution comparison accumulator. */
type Report = {rows: number; countMismatches: number; maximumError: number; worst: string};

function createReports(): Map<number, Report> {
  return new Map();
}

/** Compares every cell with h3-js; vertex counts exactly, vertices within tolerance. */
async function compareCells(
  runner: BoundaryRunner,
  cells: string[],
  reports: Map<number, Report>,
  resolutionOf: (cell: string) => number
): Promise<void> {
  const result = await runner.run(cells);
  cells.forEach((cell, row) => {
    const resolution = resolutionOf(cell);
    const report = reports.get(resolution) ?? {
      rows: 0,
      countMismatches: 0,
      maximumError: 0,
      worst: ''
    };
    reports.set(resolution, report);
    report.rows++;
    const expected = cellToBoundary(cell);
    if (result.counts[row] !== expected.length) {
      report.countMismatches++;
      report.worst = `${cell} count ${result.counts[row]} vs ${expected.length}`;
      return;
    }
    // The f32 floor: longitudes near +-180 round at 1.5e-5 degrees, and the GPU atan2 adds a few
    // ulps; the measured maximum over all resolutions is about 2.7e-5 (see the console report).
    const edgeDegrees = getHexagonEdgeLengthAvg(resolution, 'km' as never) / 111.32;
    const allowed = MAXIMUM_DEGREE_ERROR + 0.02 * edgeDegrees;
    expected.forEach(([latitude, longitude], vertex) => {
      const slot = 2 * (row * MAXIMUM_VERTICES + vertex);
      const error = getDegreeError(
        result.points[slot],
        result.points[slot + 1],
        longitude,
        latitude
      );
      if (error > report.maximumError) {
        report.maximumError = error;
        report.worst = `${cell} vertex ${vertex}`;
      }
      expect(error, `${cell} res ${resolution} vertex ${vertex}`).toBeLessThanOrEqual(allowed);
    });
  });
}

function expectAllCountsMatch(reports: Map<number, Report>, label: string): void {
  for (const [resolution, report] of reports) {
    expect(report.countMismatches, `${label} res ${resolution} count mismatches`).toBe(0);
  }
  const lines = [...reports]
    .sort(([left], [right]) => left - right)
    .map(
      ([resolution, report]) =>
        `${label} res ${resolution}: ${report.rows} cells, max error ${report.maximumError.toExponential(2)} deg (${report.worst}) count mismatches ${report.countMismatches}`
    );
  console.log(lines.join('\n'));
}

it('H3_BOUNDARY_WGSL matches h3-js for every res 0-2 cell and all pentagons', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = createRunner(device);
  const resolutionOf = (cell: string) => Number.parseInt(cell[1], 16);
  const reports = createReports();
  const base = getRes0Cells();
  const cells = new Set<string>(base);
  for (const baseCell of base) {
    for (const child of cellToChildren(baseCell, 1)) {
      cells.add(child);
    }
    for (const child of cellToChildren(baseCell, 2)) {
      cells.add(child);
    }
  }
  for (let resolution = 0; resolution <= 15; resolution++) {
    getPentagons(resolution).forEach(pentagon => cells.add(pentagon));
  }
  await compareCells(runner, [...cells], reports, resolutionOf);
  expectAllCountsMatch(reports, 'res0-2+pentagons');
  expect(reports.get(0)!.rows).toBe(122);
  expect(reports.get(1)!.rows).toBe(842);
  expect(reports.get(2)!.rows).toBe(5882);
  runner.destroy();
});

it('H3_BOUNDARY_WGSL matches h3-js around every pentagon at res 3-8', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = createRunner(device);
  const resolutionOf = (cell: string) => Number.parseInt(cell[1], 16);
  const reports = createReports();
  for (let resolution = 3; resolution <= 8; resolution++) {
    const cells = new Set<string>();
    for (const pentagon of getPentagons(resolution)) {
      gridDisk(pentagon, 2).forEach(cell => cells.add(cell));
    }
    await compareCells(runner, [...cells], reports, resolutionOf);
  }
  expectAllCountsMatch(reports, 'pentagon rings');
  runner.destroy();
});

it('H3_BOUNDARY_WGSL matches h3-js for random cells at res 3-15', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = createRunner(device);
  const resolutionOf = (cell: string) => Number.parseInt(cell[1], 16);
  const reports = createReports();
  const random = createRandom(7);
  for (let resolution = 3; resolution <= 15; resolution++) {
    const cells: string[] = [];
    for (let count = 0; count < 2000; count++) {
      cells.push(getRandomCell(random, resolution));
    }
    await compareCells(runner, cells, reports, resolutionOf);
  }
  expectAllCountsMatch(reports, 'random');
  runner.destroy();
});

// The previous local transform evaluated the extent before and after each step. It retried
// only for pentagons, and emitted a distinct status for a completed crossing away from the edge.
const PREVIOUS_SUBSTRATE_WGSL = /* wgsl */ `
fn previousCrossFace(input: DggsH3FaceIJK, quadrant: u32, dimension: i32) -> DggsH3FaceIJK {
  let neighbor = dggs_h3_get_face_neighbor(input.face, quadrant);
  var coordinate = input.coord;
  for (var rotation = 0u; rotation < neighbor.valid; rotation++) {
    coordinate = dggs_h3_ijk_rotate_60_ccw(coordinate);
  }
  let unitScale = (dimension / 3 / 2) * 3;
  return DggsH3FaceIJK(neighbor.face, dggs_h3_ijk_normalize(coordinate + neighbor.coord * unitScale), input.valid);
}

fn previousAdjust(input: DggsH3FaceIJK, dimension: i32, pentagon: bool) -> DggsH3FaceIJKOverage {
  var vertex = input;
  var overage = 0u;
  for (var crossing = 0u; crossing < select(1u, 5u, pentagon); crossing++) {
    let coordinate = vertex.coord;
    let extent = coordinate.x + coordinate.y + coordinate.z;
    if (extent <= dimension) {
      return DggsH3FaceIJKOverage(vertex, select(0u, 1u, extent == dimension));
    }
    let quadrant = select(1u, select(2u, 3u, coordinate.y > 0), coordinate.z > 0);
    vertex = previousCrossFace(vertex, quadrant, dimension);
    overage = select(2u, 1u, vertex.coord.x + vertex.coord.y + vertex.coord.z == dimension);
    if (overage == 1u) { break; }
  }
  return DggsH3FaceIJKOverage(vertex, overage);
}

fn previousSharedEdge(face: u32, neighbor: u32) -> u32 {
  for (var quadrant = 1u; quadrant <= 3u; quadrant++) {
    if (dggs_h3_get_face_neighbor(face, quadrant).face == neighbor) { return quadrant; }
  }
  return 0u;
}
`;

// Keep the pre-change transition call sites independent of the production walk. The projection,
// intersection and output helpers did not change and are shared at each precision.
function getPreviousBoundaryWGSL(usesDoubleSingle: boolean): string {
  const coordinateToPlane = usesDoubleSingle
    ? 'cellMeasuresH3CoordinateToPlane64'
    : 'dggs_h3_ijk_to_hex2d';
  return /* wgsl */ `
${PREVIOUS_SUBSTRATE_WGSL}
fn previousGetBoundary(cell: vec2u) -> CellIndexH3Boundary {
  var boundary: CellIndexH3Boundary;
  if (!dggs_h3_is_valid_cell_id(cell)) {
    return boundary;
  }
  let center = dggs_h3_get_center_face_ijk(cell);
  if (center.valid == 0u) {
    return boundary;
  }
  let isPentagon = dggs_h3_is_base_cell_pentagon(dggs_h3_get_base_cell(cell)) &&
    dggs_h3_get_leading_non_zero_digit(cell) == 0u;
  let resolution = dggs_h3_get_resolution(cell);
  let isClassIII = dggs_h3_is_resolution_class_iii(resolution);
  let vertexTotal = select(6u, 5u, isPentagon);
  var adjustedResolution = resolution;
  var centerCoord = dggs_h3_down_ap3r(dggs_h3_down_ap3(center.coord));
  if (isClassIII) {
    centerCoord = dggs_h3_down_ap7r(centerCoord);
    adjustedResolution += 1u;
  }
  let dimension = 3 * dggs_h3_get_max_dim_by_cii_resolution(adjustedResolution);
  var vertexCoords: array<vec3i, 6>;
  for (var vertex = 0u; vertex < vertexTotal; vertex++) {
    vertexCoords[vertex] = dggs_h3_ijk_normalize(
      centerCoord + dggs_h3_get_vertex_offset(resolution, vertex)
    );
  }

  var lastFace = 0xffffffffu;
  var lastOverage = 0u;
  var lastCoord = vec3i(0);
  for (var step = 0u; step <= vertexTotal; step++) {
    let vertex = step % vertexTotal;
    let adjusted = previousAdjust(
      DggsH3FaceIJK(center.face, vertexCoords[vertex], 1u), dimension, isPentagon
    );
    let current = adjusted.faceIJK;
    if (isClassIII && step > 0u) {
      if (isPentagon) {
        let currentToLast = previousSharedEdge(current.face, lastFace);
        let lastToCurrent = previousSharedEdge(lastFace, current.face);
        if (currentToLast != 0u && lastToCurrent != 0u) {
          let transformed = previousCrossFace(current, currentToLast, dimension);
          let point = cellIndexH3BoundaryIntersectFaceEdge(
            ${coordinateToPlane}(lastCoord),
            ${coordinateToPlane}(transformed.coord),
            adjustedResolution,
            lastToCurrent
          );
          cellIndexH3BoundaryPush(
            &boundary,
            cellIndexH3BoundaryHex2dToUnitVector(point, lastFace, adjustedResolution)
          );
        }
      } else if (current.face != lastFace && lastOverage != 1u) {
        let neighborFace = select(lastFace, current.face, lastFace == center.face);
        let quadrant = previousSharedEdge(center.face, neighborFace);
        let previousVertex = vertexCoords[(vertex + 5u) % 6u];
        let currentVertex = vertexCoords[vertex];
        let isAtVertex = previousVertex.x + previousVertex.y + previousVertex.z == dimension ||
          currentVertex.x + currentVertex.y + currentVertex.z == dimension;
        if (quadrant != 0u && !isAtVertex) {
          let point = cellIndexH3BoundaryIntersectFaceEdge(
            ${coordinateToPlane}(previousVertex),
            ${coordinateToPlane}(currentVertex),
            adjustedResolution,
            quadrant
          );
          cellIndexH3BoundaryPush(
            &boundary,
            cellIndexH3BoundaryHex2dToUnitVector(point, center.face, adjustedResolution)
          );
        }
      }
    }

    if (step < vertexTotal) {
      boundary.vertexOffsets[vertex] = boundary.count;
      cellIndexH3BoundaryPush(
        &boundary,
        cellIndexH3BoundaryHex2dToUnitVector(
          ${coordinateToPlane}(current.coord), current.face, adjustedResolution
        )
      );
    }
    lastFace = current.face;
    lastOverage = adjusted.overage;
    lastCoord = current.coord;
  }
  return boundary;
}
`;
}

it('published H3 face adjustment preserves coordinates, neighbor direction and the face-edge predicate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const invocationCount = 20 * 9 * 3 * 5 * 2;
  const words = await runWGSLModuleKernel(device, {
    id: 'h3-substrate-face-parity',
    inputs: {},
    invocationCount,
    outputLength: invocationCount,
    declarations: `${dggs.source}\n${PREVIOUS_SUBSTRATE_WGSL}`,
    body: `let face = index % 20u;
  let resolution = (index / 20u % 9u) * 2u;
  let quadrant = (index / 180u % 3u) + 1u;
  let dimension = 3 * dggs_h3_get_max_dim_by_cii_resolution(resolution);
  let extent = dimension + i32(index / 540u % 5u) - 2;
  let coordinate = select(
    select(vec3i(extent - 1, 0, 1), vec3i(0, extent - 1, 1), quadrant == 3u),
    vec3i(extent - 1, 1, 0), quadrant == 1u
  );
  let vertex = DggsH3FaceIJK(face, coordinate, 1u);
  let pentagon = index / 2700u != 0u;
  let before = previousAdjust(vertex, dimension, pentagon);
  let after = dggs_h3_adjust_substrate_vertex(vertex, dimension, pentagon);
  let previousDirection = previousSharedEdge(face, before.faceIJK.face);
  let currentDirection = dggs_h3_get_shared_edge(face, after.faceIJK.face);
  output[outputOffset + index] = select(0u, 1u,
    before.faceIJK.face == after.faceIJK.face &&
    all(before.faceIJK.coord == after.faceIJK.coord) &&
    (before.overage == 1u) == (after.overage == 1u) &&
    previousDirection == currentDirection
  );`
  });
  expect(words).toEqual(new Uint32Array(invocationCount).fill(1));
});

it('published H3 integer walk preserves ordered boundary words and vertex offsets at both precisions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The resolution-three pentagon inserts a distortion vertex at every edge crossing.
  const crossingPentagon = '830800fffffffff';
  const cells = new Set([crossingPentagon, ...getRes0Cells()]);
  for (const cell of getRes0Cells()) {
    for (const resolution of [1, 2]) {
      cellToChildren(cell, resolution).forEach(child => cells.add(child));
    }
  }
  for (let resolution = 0; resolution <= 15; resolution++) {
    for (const pentagon of getPentagons(resolution)) {
      gridDisk(pentagon, 1).forEach(cell => cells.add(cell));
    }
    for (const [latitude, longitude] of [
      [90, 0],
      [-90, 0],
      [0, 180],
      [0, 0]
    ]) {
      cells.add(latLngToCell(latitude, longitude, resolution));
    }
  }
  cells.add('8b0800000002fff');
  for (const usesDoubleSingle of [false, true]) {
    const source = usesDoubleSingle ? H3_MEASURES_FP64_WGSL : H3_BOUNDARY_WGSL;
    const before = createRunner(
      device,
      source + getPreviousBoundaryWGSL(usesDoubleSingle),
      usesDoubleSingle,
      'previousGetBoundary'
    );
    const after = createRunner(device, source, usesDoubleSingle);
    try {
      const expected = await before.run([...cells]);
      const actual = await after.run([...cells]);
      expect(expected.counts[0]).toBe(cellToBoundary(crossingPentagon).length);
      expect(expected.offsets.slice(0, 6)).toEqual([0, 2, 4, 6, 8, 0]);
      expect(actual.counts).toEqual(expected.counts);
      expect(actual.offsets).toEqual(expected.offsets);
      expect(new Uint32Array(actual.points.buffer)).toEqual(
        new Uint32Array(expected.points.buffer)
      );
    } finally {
      before.destroy();
      after.destroy();
    }
  }
}, 180_000);

/** A uniformly random valid H3 cell at `resolution` (random base cell and digits). */
function getRandomCell(random: () => number, resolution: number): string {
  const baseCells = getRes0Cells();
  let cell = baseCells[Math.floor(random() * baseCells.length)];
  for (let level = 1; level <= resolution; level++) {
    const children = cellToChildren(cell, level);
    cell = children[Math.floor(random() * children.length)];
  }
  return cell;
}

/**
 * Vectors whose [longitude, latitude] pair is missing, extra, nonfinite or more than
 * `MAXIMUM_DEGREE_ERROR` from the float32-rounded `Math.atan2` reference. Written so that NaN
 * fails (TOOL-109).
 */
function getUnitVectorLngLatMismatches(
  vectors: [number, number, number][],
  points: ArrayLike<number>
): string[] {
  const mismatches: string[] = [];
  if (points.length !== 2 * vectors.length) {
    mismatches.push(`length ${points.length} != ${2 * vectors.length}`);
  }
  const isClose = (actual: number, expected: number) =>
    Number.isFinite(actual) && Math.abs(actual - expected) <= MAXIMUM_DEGREE_ERROR;
  vectors.forEach(([x, y, z], index) => {
    const [fx, fy, fz] = [x, y, z].map(Math.fround);
    const longitude = (Math.atan2(fy, fx) * 180) / Math.PI;
    const latitude = (Math.atan2(fz, Math.hypot(fx, fy)) * 180) / Math.PI;
    const actualLongitude = points[2 * index];
    const actualLatitude = points[2 * index + 1];
    if (!isClose(actualLongitude, longitude)) {
      mismatches.push(
        `(${Object.is(x, -0) ? '-0' : x}, ${y}) longitude ${actualLongitude} vs ${longitude}`
      );
    }
    if (!isClose(actualLatitude, latitude)) {
      mismatches.push(
        `(${Object.is(x, -0) ? '-0' : x}, ${y}) latitude ${actualLatitude} vs ${latitude}`
      );
    }
  });
  return mismatches;
}

it('H3 boundary longitude guards atan2 against a signed-zero second argument', async () => {
  // Direct test of cellIndexH3BoundaryUnitVectorToLngLat, the guarded atan2 call site. The unit
  // vectors come from a storage buffer, so the compiler cannot fold the signed zeros. On the test
  // GPU a bare atan2(y, -0.0) returns -sign(y) * pi / 2 (FX-17); the CPU reference is Math.atan2.
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const vectors: [number, number, number][] = [];
  for (const x of [0, -0]) {
    for (const y of [1, -1, 0.6, -0.6, 1e-7, -1e-7]) {
      vectors.push([x, y, Math.sqrt(Math.max(0, 1 - y * y))]);
    }
  }
  // Ordinary quadrants, including x just off zero on both sides.
  for (const [x, y] of [
    [0.6, 0.8],
    [-0.6, 0.8],
    [-0.6, -0.8],
    [0.6, -0.8],
    [-1e-7, 1],
    [-1e-7, -1],
    [1e-7, -1]
  ]) {
    vectors.push([x, y, 0]);
  }
  const words = await runWGSLModuleKernel(device, {
    id: 'h3-boundary-guarded-atan2',
    inputs: {vectors: Float32Array.from(vectors.flat())},
    outputLength: vectors.length * 2,
    invocationCount: vectors.length,
    declarations: `${dggs.source}\n${H3_BOUNDARY_WGSL}`,
    body: `let unitVector = vec3f(vectors[vectorsOffset + 3u * index], vectors[vectorsOffset + 3u * index + 1u], vectors[vectorsOffset + 3u * index + 2u]);
  let point = cellIndexH3BoundaryUnitVectorToLngLat(unitVector);
  output[outputOffset + 2u * index] = bitcast<u32>(point.x);
  output[outputOffset + 2u * index + 1u] = bitcast<u32>(point.y);`
  });
  const points = getFloatWords(words);
  const mismatches = getUnitVectorLngLatMismatches(vectors, points);
  expect(mismatches).toEqual([]);
});
