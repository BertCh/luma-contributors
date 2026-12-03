// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  HEIGHT_CONTROL_CANDIDATES_PER_TILE,
  HEIGHT_CONTROL_PIXEL_WORD_COUNT,
  HEIGHT_CONTROL_TILE_WORD_COUNT
} from './image-height-control-parameters';

export const HEIGHT_CONTROL_PIXEL_LAYOUT_WGSL = /* wgsl */ `
const MISSING_CONTROL_INDEX = 0xffffffffu;
const PIXEL_CONTROL_WORDS = ${HEIGHT_CONTROL_PIXEL_WORD_COUNT}u;
`;

export const HEIGHT_CONTROL_TILE_LAYOUT_WGSL = /* wgsl */ `
const TILE_CONTROL_WORDS = ${HEIGHT_CONTROL_TILE_WORD_COUNT}u;
`;

export function getHeightControlTileWGSL(
  width: number,
  height: number,
  tileColumns: number,
  tileRows: number
): string {
  return /* wgsl */ `
${HEIGHT_CONTROL_PIXEL_LAYOUT_WGSL}
const TILE_COUNT = ${tileColumns * tileRows}u;
const CANDIDATES_PER_TILE = ${HEIGHT_CONTROL_CANDIDATES_PER_TILE}u;

fn getControlTile(cell: u32) -> u32 {
  let column = (cell % ${width}u) * ${tileColumns}u / ${width}u;
  let row = (cell / ${width}u) * ${tileRows}u / ${height}u;
  return row * ${tileColumns}u + column;
}
`;
}

export const HEIGHT_CONTROL_ELIGIBILITY_WGSL = /* wgsl */ `
${HEIGHT_CONTROL_PIXEL_LAYOUT_WGSL}
${IS_FINITE_VALUE_WGSL}
`;

export const HEIGHT_CONTROL_ELIGIBILITY_BODY = /* wgsl */ `
let confidenceValue = confidence[confidenceOffset + index];
let minimumConfidence = controlParameters[controlParametersOffset];
let eligible = state[stateOffset] == 1.0 && mask[maskOffset + index] != 0u &&
  depthValidity[depthValidityOffset + index] != 0u && isFiniteValue(depth[depthOffset + index]) &&
  isFiniteValue(confidenceValue) && confidenceValue >= minimumConfidence && confidenceValue <= 1.0;
// Positive float bits sort by confidence. Canonicalize signed zero and reserve key zero for a miss.
let confidenceBits = select(0u, bitcast<u32>(confidenceValue), confidenceValue > 0.0);
pixelControls[pixelControlsOffset + PIXEL_CONTROL_WORDS * index] =
  select(0u, confidenceBits + 1u, eligible);
`;

export function getHeightControlTraversalWGSL(maximumSteps: number): string {
  return /* wgsl */ `
const MAXIMUM_CONTROL_STEPS = ${maximumSteps}u;
const CONTROL_MAXIMUM_FLOAT = 0x1.fffffep127f;
// Cover float32 rounding of the edge subtraction and division on each axis.
const CROSSING_RELATIVE_MARGIN = 0x1p-20f;

struct GroundHit {
  cell: u32,
  inverseDepth: f32,
  unresolved: bool,
}

fn clipControlAxis(origin: f32, direction: f32, upper: f32) -> vec2f {
  if (direction == 0.0) {
    if (origin < 0.0 || origin >= upper) { return vec2f(1.0, 0.0); }
    return vec2f(-CONTROL_MAXIMUM_FLOAT, CONTROL_MAXIMUM_FLOAT);
  }
  let first = -origin / direction;
  let last = (upper - origin) / direction;
  return vec2f(min(first, last), max(first, last));
}

fn nextControlBoundary(origin: f32, direction: f32, cell: i32, step: i32) -> f32 {
  if (step == 0) { return CONTROL_MAXIMUM_FLOAT; }
  let edge = cell + i32(step > 0);
  return (f32(edge) - origin) / direction;
}

fn getFarControlHit(ray: vec3f, eyeElevation: f32) -> GroundHit {
  let farDepth = getParameter(15u);
  let cell = getCell(ray, farDepth);
  if (cell != MISSING_CELL) {
    let ground = terrain[terrainOffset + cell];
    let difference = ground - eyeElevation;
    if (terrainValidity[terrainValidityOffset + cell] == 0u ||
        !isFiniteValue(ground) || !isFiniteValue(difference)) {
      return GroundHit(MISSING_CONTROL_INDEX, 0.0, true);
    }
    if (difference / ray.z == farDepth) { return GroundHit(cell, 1.0 / farDepth, false); }
  }
  return GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
}

fn findVisibleGroundControl(imagePixel: u32) -> GroundHit {
  let missing = GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
  let unresolved = GroundHit(MISSING_CONTROL_INDEX, 0.0, true);
  let ray = getRay(imagePixel);
  if (!isFiniteValue(ray.x) || !isFiniteValue(ray.y) || !isFiniteValue(ray.z)) {
    return unresolved;
  }
  // Only a descending ray can see the top of a piecewise-constant column from above.
  if (ray.z >= 0.0) { return missing; }
  let eye = getParameterVector(0u);
  let dimensions = vec2i(i32(CELL_WIDTH), i32(CELL_HEIGHT));
  let columns = clipControlAxis(eye.x, ray.x, f32(CELL_WIDTH));
  let rows = clipControlAxis(eye.y, ray.y, f32(CELL_HEIGHT));
  // Terrain in front of the camera's near clip can still occlude a potential control.
  var entry = max(0.0, max(columns.x, rows.x));
  let farDepth = getParameter(15u);
  let exit = min(farDepth, min(columns.y, rows.y));
  if (entry > exit) { return missing; }
  if (entry == exit) {
    if (exit == farDepth && (columns.x == farDepth || rows.x == farDepth) &&
        columns.y > farDepth && rows.y > farDepth) {
      return getFarControlHit(ray, eye.z);
    }
    // Rounded entry and exit can hide an entire sliver of the footprint.
    return unresolved;
  }
  let location = eye.xy + entry * ray.xy;
  if (!isFiniteValue(location.x) || !isFiniteValue(location.y)) { return unresolved; }
  if (entry > 0.0) {
    // The clipped entrance may round onto an interior grid line on the other axis.
    let nearestEdge = round(location);
    let entryMargin = (abs(eye.xy) + abs(entry * ray.xy)) * CROSSING_RELATIVE_MARGIN;
    let interiorColumn = nearestEdge.x > 0.0 && nearestEdge.x < f32(CELL_WIDTH);
    let interiorRow = nearestEdge.y > 0.0 && nearestEdge.y < f32(CELL_HEIGHT);
    if ((interiorColumn && ray.x != 0.0 && abs(location.x - nearestEdge.x) <= entryMargin.x) ||
        (interiorRow && ray.y != 0.0 && abs(location.y - nearestEdge.y) <= entryMargin.y)) {
      return unresolved;
    }
  }
  let initial = select(floor(location), ceil(location) - vec2f(1.0), ray.xy < vec2f(0.0));
  var cell = vec2i(clamp(initial, vec2f(0.0), vec2f(dimensions - vec2i(1))));
  let step = vec2i(sign(ray.xy));
  for (var stepIndex = 0u; stepIndex < MAXIMUM_CONTROL_STEPS; stepIndex++) {
    // Derive each edge depth from its integer lattice coordinate to avoid accumulating drift.
    let columnExit = nextControlBoundary(eye.x, ray.x, cell.x, step.x);
    let rowExit = nextControlBoundary(eye.y, ray.y, cell.y, step.y);
    let firstCrossing = min(columnExit, rowExit);
    let crossingMargin = max(0x1p-126f, max(abs(columnExit), abs(rowExit)) * CROSSING_RELATIVE_MARGIN);
    let ambiguousCrossing = step.x != 0 && step.y != 0 &&
      isFiniteValue(columnExit) && isFiniteValue(rowExit) && firstCrossing - exit <= crossingMargin &&
      abs(columnExit - rowExit) <= crossingMargin;
    let cellExit = min(exit, min(columnExit, rowExit));
    if (cellExit > entry) {
      let cellIndex = u32(cell.y) * CELL_WIDTH + u32(cell.x);
      let ground = terrain[terrainOffset + cellIndex];
      let elevationDifference = ground - eye.z;
      if (terrainValidity[terrainValidityOffset + cellIndex] == 0u ||
          !isFiniteValue(ground) || !isFiniteValue(elevationDifference)) { return unresolved; }
      let cameraDepth = elevationDifference / ray.z;
      // An entry below a higher neighbour is blocked by its side, which is not a top control.
      if (cameraDepth < entry) { return missing; }
      if (cameraDepth <= cellExit) {
        if (ambiguousCrossing && firstCrossing - cameraDepth <= crossingMargin) { return unresolved; }
        if (getCell(ray, cameraDepth) == cellIndex) {
          if (!depthInRange(cameraDepth)) { return missing; }
          return GroundHit(cellIndex, 1.0 / cameraDepth, false);
        }
        // At a shared edge, only the half-open containing cell owns the top intersection.
        if (cameraDepth < cellExit) { return unresolved; }
      }
    }
    // Rounded equal crossings can conceal a real interval in one of the two adjoining cells.
    if (ambiguousCrossing) { return unresolved; }
    if (cellExit >= exit) {
      if (exit == farDepth) { return getFarControlHit(ray, eye.z); }
      return missing;
    }
    cell += vec2i(select(0, step.x, columnExit < rowExit), select(0, step.y, rowExit < columnExit));
    if (any(cell < vec2i(0)) || any(cell >= dimensions)) { return missing; }
    entry = max(entry, cellExit);
  }
  return unresolved;
}
`;
}

export const HEIGHT_CONTROL_TRAVERSAL_BODY = /* wgsl */ `
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let confidenceKey = pixelControls[word];
var hit = GroundHit(MISSING_CONTROL_INDEX, 0.0, false);
if (confidenceKey != 0u) { hit = findVisibleGroundControl(index); }
pixelControls[word + 1u] = hit.cell;
pixelControls[word + 2u] = bitcast<u32>(hit.inverseDepth);
unresolvedRays[unresolvedRaysOffset + index] = u32(hit.unresolved);
if (hit.inverseDepth > 0.0) {
  atomicMax(&tileSelection[tileSelectionOffset + getControlTile(hit.cell)], confidenceKey);
}
`;

export function getHeightControlSelectBody(candidateRank: 0 | 1): string {
  return /* wgsl */ `
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let cell = pixelControls[word + 1u];
if (cell == MISSING_CONTROL_INDEX) { return; }
let tile = getControlTile(cell);
let rankBase = ${2 * candidateRank}u * TILE_COUNT;
${candidateRank === 1 ? `if (index == atomicLoad(&tileSelection[tileSelectionOffset + TILE_COUNT + tile])) { return; }` : ''}
// Separate dispatches make every winning confidence visible before pixels race on the tie key.
if (pixelControls[word] == atomicLoad(&tileSelection[tileSelectionOffset + rankBase + tile])) {
  atomicMin(&tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + tile], index);
}
`;
}

export const HEIGHT_CONTROL_BACKUP_SCORE_BODY = /* wgsl */ `
let word = pixelControlsOffset + PIXEL_CONTROL_WORDS * index;
let cell = pixelControls[word + 1u];
if (cell == MISSING_CONTROL_INDEX) { return; }
let tile = getControlTile(cell);
if (index != atomicLoad(&tileSelection[tileSelectionOffset + TILE_COUNT + tile])) {
  atomicMax(&tileSelection[tileSelectionOffset + 2u * TILE_COUNT + tile], pixelControls[word]);
}
`;

export const HEIGHT_CONTROL_GATHER_BODY = /* wgsl */ `
let rankBase = 2u * TILE_COUNT * (index / TILE_COUNT);
let pixel = tileSelection[tileSelectionOffset + rankBase + TILE_COUNT + index % TILE_COUNT];
let tileWord = tileControlsOffset + TILE_CONTROL_WORDS * index;
tileControls[tileWord] = pixel;
tileControls[tileWord + 1u] = MISSING_CONTROL_INDEX;
tileControls[tileWord + 2u] = 0u;
tileControls[tileWord + 3u] = 0u;
if (pixel == MISSING_CONTROL_INDEX) { return; }
let pixelWord = pixelControlsOffset + PIXEL_CONTROL_WORDS * pixel;
tileControls[tileWord + 1u] = pixelControls[pixelWord + 1u];
tileControls[tileWord + 2u] = bitcast<u32>(depth[depthOffset + pixel]);
tileControls[tileWord + 3u] = pixelControls[pixelWord + 2u];
`;
