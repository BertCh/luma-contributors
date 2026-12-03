// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS,
  ROCKFALL_PARAMETER_PREFIX
} from './terrain-rockfall-ensemble-parameters';

export const ROCKFALL_CELL_WORDS = 4;

export function getRockfallSegmentWGSL(swept = false): string {
  return /* wgsl */ `
const IN_PROGRESS: u32 = 0u;
const STOPPED: u32 = 1u;
const EXITED: u32 = 2u;
const MISSING_TERRAIN: u32 = 3u;
const UNSAFE_CROSSING: u32 = 4u;
const WALK_LIMIT: u32 = 5u;
const INVALID_MOTION: u32 = 6u;
const NO_CELL: u32 = 0xffffffffu;
const GRID_EDGE_TOLERANCE: f32 = 0.000001;
const CONTACT_TOLERANCE: f32 = 0.0025;

struct TerrainFace {
  origin: vec2f,
  height: f32,
  rise: vec2f,
  present: bool,
}
struct Segment {
  first: vec3f,
  delta: vec3f,
  firstEnergy: f32,
  lastEnergy: f32,
}
struct WalkResult {
  outcome: u32,
  cell: u32,
}

fn terrainIndex(vertex: vec2i) -> u32 {
  return u32(vertex.y) * GRID_WIDTH + u32(vertex.x);
}

fn hasElevation(cell: u32) -> bool {
  return parameters[parametersOffset + ${ROCKFALL_PARAMETER_PREFIX}u + cell] != 0.0;
}

fn elevationAt(cell: u32) -> f32 {
  return parameters[parametersOffset + ${ROCKFALL_PARAMETER_PREFIX}u + GRID_WIDTH * GRID_HEIGHT + cell];
}

fn worldOffset(pixel: vec2f) -> vec2f {
  let column = vec2f(parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
  let row = vec2f(parameters[parametersOffset + 8u], parameters[parametersOffset + 9u]);
  return column * pixel.x + row * pixel.y;
}

fn toGrid(position: vec3f) -> vec3f {
  let column = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let row = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  return vec3f(dot(position.xy, column), dot(position.xy, row), position.z);
}

fn gridEnd() -> vec2f {
  return vec2f(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
}

fn quadInGrid(quad: vec2i) -> bool {
  return all(quad >= vec2i(0)) && all(quad < vec2i(i32(GRID_WIDTH) - 1, i32(GRID_HEIGHT) - 1));
}

fn terrainFace(quad: vec2i, columnSide: bool) -> TerrainFace {
  let first = terrainIndex(quad);
  let last = first + GRID_WIDTH + 1u;
  let middle = first + select(GRID_WIDTH, 1u, columnSide);
  if (!hasElevation(first) || !hasElevation(middle) || !hasElevation(last)) {
    return TerrainFace(vec2f(0.0), 0.0, vec2f(0.0), false);
  }
  let low = elevationAt(first);
  let high = elevationAt(last);
  let between = elevationAt(middle);
  let rise = select(vec2f(high - between, between - low), vec2f(between - low, high - between), columnSide);
  return TerrainFace(vec2f(quad), low, rise, true);
}

// On a shared edge or vertex, any incident available face owns the same interpolated edge height.
fn faceAt(pixel: vec2f) -> TerrainFace {
  let upperQuad = vec2i(floor(pixel + vec2f(GRID_EDGE_TOLERANCE)));
  let touchesBoundary = abs(pixel - vec2f(upperQuad)) <= vec2f(GRID_EDGE_TOLERANCE);
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      if ((rowOffset == 1 && !touchesBoundary.y) ||
          (columnOffset == 1 && !touchesBoundary.x)) { continue; }
      let quad = upperQuad - vec2i(columnOffset, rowOffset);
      if (!quadInGrid(quad)) { continue; }
      let local = pixel - vec2f(quad);
      if (local.x + GRID_EDGE_TOLERANCE >= local.y) {
        let face = terrainFace(quad, true);
        if (face.present) { return face; }
      }
      if (local.y + GRID_EDGE_TOLERANCE >= local.x) {
        let face = terrainFace(quad, false);
        if (face.present) { return face; }
      }
    }
  }
  return TerrainFace(vec2f(0.0), 0.0, vec2f(0.0), false);
}

fn cellAt(pixel: vec2f) -> u32 {
  return terrainIndex(vec2i(floor(clamp(pixel, vec2f(0.0), gridEnd()) + vec2f(0.5))));
}

fn recordCell(realization: u32, cell: u32, previousCell: u32, energy: f32) {
  let cellWord = cellLedgerOffset + ${ROCKFALL_CELL_WORDS}u * cell;
  if (cell != previousCell) {
    let visitationWord = visitationOffset + cell * VISIT_WORDS_PER_CELL + (realization >> 5u);
    let bit = 1u << (realization & 31u);
    let previouslyVisited = atomicOr(&visitation[visitationWord], bit);
    if ((previouslyVisited & bit) == 0u) {
      atomicAdd(&cellLedger[cellWord], 1u);
    }
    atomicAdd(&cellLedger[cellWord + 1u], 1u);
  }
  // Finite nonnegative float32 values sort by their unsigned bit patterns.
  atomicMax(&cellLedger[cellWord + 2u], bitcast<u32>(energy));
}

fn aboveSurface(face: TerrainFace, position: vec3f) -> bool {
  // Compare relative heights to avoid re-adding a large shared elevation datum.
  let heightOverVertex = position.z - face.height;
  let surfaceRise = dot(position.xy - face.origin, face.rise);
  return heightOverVertex - surfaceRise >= -CONTACT_TOLERANCE;
}

fn walkPiece(
  segment: Segment, firstTime: f32, lastTime: f32, realization: u32, cell: u32, publish: bool
) -> WalkResult {
  let midpoint = segment.first.xy + segment.delta.xy * ((firstTime + lastTime) * 0.5);
  if (any(midpoint < -vec2f(GRID_EDGE_TOLERANCE)) ||
      any(midpoint > gridEnd() + vec2f(GRID_EDGE_TOLERANCE))) {
    return WalkResult(EXITED, cell);
  }
  let nextCell = cellAt(midpoint);
  let face = faceAt(clamp(midpoint, vec2f(0.0), gridEnd()));
  if (!hasElevation(nextCell) || !face.present) {
    return WalkResult(MISSING_TERRAIN, cell);
  }

  if (!publish) {
    // On this interval both heights are linear on the same triangle. Their extrema occur at
    // the interval ends, including the diagonal and grid boundaries checked by the walk.
    if (!aboveSurface(face, segment.first + segment.delta * firstTime) ||
        !aboveSurface(face, segment.first + segment.delta * lastTime)) {
      return WalkResult(UNSAFE_CROSSING, cell);
    }
  } else {
    let energyRise = segment.lastEnergy - segment.firstEnergy;
    let peakTime = select(firstTime, lastTime, energyRise >= 0.0);
    let peakEnergy = segment.firstEnergy + energyRise * peakTime;
    recordCell(realization, nextCell, cell, max(0.0, peakEnergy));
  }
  return WalkResult(IN_PROGRESS, nextCell);
}

fn nextGridLine(position: f32, delta: f32) -> f32 {
  // Half-grid lines include both raster cell boundaries and integer collider-quad edges.
  return select(ceil(position * 2.0) - 1.0, floor(position * 2.0) + 1.0, delta > 0.0) * 0.5;
}

fn crossingTime(position: f32, delta: f32, line: f32) -> f32 {
  if (delta == 0.0) { return 2.0; }
  return (line - position) / delta;
}

${getRockfallSegmentWalkWGSL(swept ? 'clipped' : 'discrete')}

fn supportVertex(vertex: vec2i, center: vec3f) -> vec3f {
  return vec3f(worldOffset(vec2f(vertex) - center.xy), elevationAt(terrainIndex(vertex)) - center.z);
}

fn edgeDistanceSquared(first: vec3f, second: vec3f) -> f32 {
  let edge = second - first;
  let point = first + edge * clamp(-dot(first, edge) / dot(edge, edge), 0.0, 1.0);
  if (point.z > CONTACT_TOLERANCE) { return 1e30; }
  return dot(point, point);
}

fn touchesFace(quad: vec2i, columnSide: bool, center: vec3f, toleranceSquared: f32) -> bool {
  if (!terrainFace(quad, columnSide).present) { return false; }
  let first = supportVertex(quad, center);
  let second = supportVertex(quad + select(vec2i(0, 1), vec2i(1, 0), columnSide), center);
  let third = supportVertex(quad + vec2i(1), center);
  let normal = normalize(cross(second - first, third - first));
  let distance = dot(first, normal);
  let projection = distance * normal;
  if (projection.z <= CONTACT_TOLERANCE &&
      dot(cross(second - first, projection - first), normal) >= 0.0 &&
      dot(cross(third - second, projection - second), normal) >= 0.0 &&
      dot(cross(first - third, projection - third), normal) >= 0.0 &&
      distance * distance <= toleranceSquared) {
    return true;
  }
  return min(min(edgeDistanceSquared(first, second), edgeDistanceSquared(second, third)),
    edgeDistanceSquared(third, first)) <= toleranceSquared;
}

fn hasTerrainSupport(center: vec3f) -> bool {
  let radius = parameters[parametersOffset + 10u] + CONTACT_TOLERANCE;
  let base = vec2i(floor(center.xy));
  // The radius is smaller than the perpendicular spacing of both families of grid lines.
  // The tolerance only classifies contact with the local 3 × 3 neighborhood.
  for (var row = -1; row <= 1; row++) {
    for (var column = -1; column <= 1; column++) {
      let quad = base + vec2i(column, row);
      if (quadInGrid(quad) &&
          (touchesFace(quad, true, center, radius * radius) ||
           touchesFace(quad, false, center, radius * radius))) { return true; }
    }
  }
  return false;
}
`;
}

export const ROCKFALL_SEGMENT_WGSL = getRockfallSegmentWGSL();

/** Both observers traverse identical half-grid and diagonal boundaries. */
export function getRockfallSegmentWalkWGSL(mode: 'discrete' | 'clipped' | 'swept'): string {
  const swept = mode === 'swept';
  const functionHeader = swept
    ? 'fn walkSweptSegment(segment: Segment, worldFirst: vec3f, worldLast: vec3f, previousCell: u32) -> SweptWalkResult {'
    : `fn walkSegment(segment: Segment, realization: u32, previousCell: u32, publish: bool${mode === 'clipped' ? ', stopTime: f32' : ''}) -> WalkResult {`;
  const stopTime = mode === 'clipped' ? 'stopTime' : '1.0';
  const maximumIntervals = swept
    ? 'MAXIMUM_SWEEP_ITERATIONS'
    : `${GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS}u`;
  const piece = (endTime: string) =>
    swept
      ? `sweepPiece(segment, worldFirst, worldLast, firstTime, ${endTime}, cell)`
      : `walkPiece(segment, firstTime, ${endTime}, realization, cell, publish)`;
  const result = (outcome: string) =>
    swept ? `noSweptContact(${outcome}, cell, firstTime)` : `WalkResult(${outcome}, cell)`;
  return /* wgsl */ `
${functionHeader}
  var columnLine = nextGridLine(segment.first.x, segment.delta.x);
  var rowLine = nextGridLine(segment.first.y, segment.delta.y);
  let columnStep = select(-0.5, 0.5, segment.delta.x > 0.0);
  let rowStep = select(-0.5, 0.5, segment.delta.y > 0.0);
  var firstTime = 0.0;
  var cell = previousCell;
  for (var interval = 0u; interval < ${maximumIntervals}; interval++) {
    let columnTime = crossingTime(segment.first.x, segment.delta.x, columnLine);
    let rowTime = crossingTime(segment.first.y, segment.delta.y, rowLine);
    let lastTime = min(${stopTime}, min(columnTime, rowTime));
    if (lastTime > firstTime) {
      let midpoint = segment.first.xy + segment.delta.xy * ((firstTime + lastTime) * 0.5);
      let quad = floor(midpoint);
      let diagonalTime = crossingTime(
        segment.first.y - segment.first.x, segment.delta.y - segment.delta.x, quad.y - quad.x
      );
      if (diagonalTime > firstTime && diagonalTime < lastTime) {
        let firstPiece = ${piece('diagonalTime')};
        if (firstPiece.outcome != IN_PROGRESS) { return firstPiece; }
        cell = firstPiece.cell;
        firstTime = diagonalTime;
      }
      let lastPiece = ${piece('lastTime')};
      if (lastPiece.outcome != IN_PROGRESS) { return lastPiece; }
      cell = lastPiece.cell;
      firstTime = lastTime;
    }
    if (lastTime >= ${stopTime}) { return ${result('IN_PROGRESS')}; }
    if (columnTime <= rowTime) { columnLine += columnStep; }
    if (rowTime <= columnTime) { rowLine += rowStep; }
  }
  return ${result('WALK_LIMIT')};
}
`;
}
