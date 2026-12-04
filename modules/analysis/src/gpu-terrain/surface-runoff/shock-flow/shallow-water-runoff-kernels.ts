// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MINIMUM_NORMAL_TIME_STEP} from '../../../analysis-core/adaptive-time-step/adaptive-time-step-parameters';
import {RUNOFF_LEDGER_WORD_COUNT} from '../terrain-surface-runoff-kernels';
import {RUNOFF_PARAMETER_SLOT as SLOT} from '../terrain-surface-runoff-parameters';
import {
  ACCEPTED_CELL_WORD_COUNT,
  PREDICTED_CELL_WORD_COUNT,
  TRIAL_CELL_WORD_COUNT,
  TRIAL_FACE_WORD_COUNT,
  TRIAL_SUMMARY_WORD_COUNT
} from './shallow-water-runoff-parameters';

export const SHALLOW_WATER_CONTROL_WGSL = /* wgsl */ `
const RUNNING: u32 = 6u;
const REJECTIONS: u32 = 7u;
const STEP_REJECTIONS: u32 = 8u;
const RETRY_LIMIT: u32 = 9u;
const TERMINAL_CFL: u32 = 10u;
const MINIMUM_DURATION_REACHED: u32 = 11u;
const MINIMUM_DURATION: f32 = ${MINIMUM_NORMAL_TIME_STEP};
`;

export const SHALLOW_WATER_BUDGETS_WGSL = /* wgsl */ `
override REQUESTED_STEPS: u32;
override ATTEMPT_BUDGET: u32;
`;

export const SHALLOW_WATER_STATE_WGSL = /* wgsl */ `
const CELL_WORDS: u32 = ${ACCEPTED_CELL_WORD_COUNT}u;
const PREDICTED_WORDS: u32 = ${PREDICTED_CELL_WORD_COUNT}u;
const FACE_WORDS: u32 = ${TRIAL_FACE_WORD_COUNT}u;
const TRIAL_WORDS: u32 = ${TRIAL_CELL_WORD_COUNT}u;
const LEDGER_WORDS: u32 = ${RUNOFF_LEDGER_WORD_COUNT}u;
const SUMMARY_WORDS: u32 = ${TRIAL_SUMMARY_WORD_COUNT}u;

fn finiteVector(values: vec3<f32>) -> bool {
  return isFiniteValue(values.x) && isFiniteValue(values.y) && isFiniteValue(values.z);
}

fn finiteFaces(values: vec4<f32>) -> bool {
  return finiteVector(values.xyz) && isFiniteValue(values.w);
}

fn waveSpeed(waterDepth: f32) -> f32 {
  return sqrt(GRAVITY) * sqrt(waterDepth);
}

fn pressure(waterDepth: f32) -> f32 {
  return (0.5 * GRAVITY * waterDepth) * waterDepth;
}

fn cellVelocity(conserved: vec3<f32>, dryDepth: f32) -> vec2<f32> {
  if (conserved.x <= dryDepth) { return vec2<f32>(0.0); }
  return conserved.yz / conserved.x;
}

fn speedMagnitude(velocity: vec2<f32>) -> f32 {
  let scale = max(abs(velocity.x), abs(velocity.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(velocity / scale);
}

fn normalOrder(values: vec3<f32>, columnFace: bool) -> vec3<f32> {
  return select(values.xzy, values, columnFace);
}

fn fluxFromVelocity(waterDepth: f32, velocity: vec2<f32>) -> vec3<f32> {
  let discharge = waterDepth * velocity.x;
  return vec3<f32>(discharge, discharge * velocity.x + pressure(waterDepth),
    discharge * velocity.y);
}

fn physicalFlux(normalState: vec3<f32>) -> vec3<f32> {
  return fluxFromVelocity(normalState.x, cellVelocity(normalState, 0.0));
}
`;

export const SHALLOW_WATER_EDGE_WGSL = /* wgsl */ `
struct ShallowWaterEdge {
  depthWords: vec2<f32>,
  momentum: vec2<f32>,
}

fn edgeDepth(edge: ShallowWaterEdge) -> f32 {
  return edge.depthWords.x + edge.depthWords.y;
}

fn exceedsDryDepth(depthWords: vec2<f32>, dryDepth: f32) -> bool {
  let difference = addRunoffChange(depthWords, -dryDepth);
  return difference.x > 0.0 || (difference.x == 0.0 && difference.y > 0.0);
}

fn edgeConserved(edge: ShallowWaterEdge) -> vec3<f32> {
  return vec3<f32>(edgeDepth(edge), edge.momentum);
}
`;

export const SHALLOW_WATER_LOAD_CELL_WGSL = /* wgsl */ `
fn loadDepth(cell: u32) -> vec2<f32> {
  let base = acceptedOffset + CELL_WORDS * cell;
  return vec2<f32>(accepted[base], accepted[base + 1u]);
}

fn loadCell(cell: u32) -> vec3<f32> {
  let base = acceptedOffset + CELL_WORDS * cell;
  let words = loadDepth(cell);
  return vec3<f32>(words.x + words.y, accepted[base + 2u], accepted[base + 3u]);
}

fn getDryDepth() -> f32 {
  return settings[settingsOffset + ${SLOT.dryDepth}u];
}

fn cellRate(conserved: vec3<f32>, size: vec2<f32>) -> f32 {
  let velocity = cellVelocity(conserved, getDryDepth());
  let rate = (abs(velocity) + vec2<f32>(waveSpeed(conserved.x))) / size;
  return rate.x + rate.y;
}

fn isUsableCell(cell: u32, conserved: vec3<f32>, size: vec2<f32>) -> bool {
  let base = acceptedOffset + CELL_WORDS * cell;
  return finiteVector(conserved) && conserved.x >= 0.0 && isNonnegative(accepted[base]) &&
    isNonnegative(accepted[base + 4u]) &&
    (conserved.x > 0.0 || all(conserved.yz == vec2<f32>(0.0))) &&
    isNonnegative(cellRate(conserved, size)) &&
    isNonnegative(speedMagnitude(cellVelocity(conserved, getDryDepth())));
}

fn hasUsableGeometry(size: vec2<f32>) -> bool {
  let area = size.x * size.y;
  return size.x > 0.0 && size.y > 0.0 && area > 0.0 && isFiniteValue(area);
}
`;

export const SHALLOW_WATER_RATE_BODY = /* wgsl */ `
  let size = getGroundCellSize(index / WIDTH);
  var rate = INVALID_DEPTH;
  if (hasUsableGeometry(size)) {
    rate = 0.0;
    if (isActive(index)) {
      let conserved = loadCell(index);
      let storageVolume = getStorageVolume(loadDepth(index), size.x * size.y);
      rate = select(INVALID_DEPTH, cellRate(conserved, size),
        isUsableCell(index, conserved, size) && isNonnegative(storageVolume));
    }
  }
  terms[termsOffset + index] = rate;
`;

export function getShallowWaterInitializeControl(arm: string, disarm: string): string {
  return /* wgsl */ `
  let duration = settings[settingsOffset + ${SLOT.timeStep}u];
  let courant = settings[settingsOffset + ${SLOT.courantFactor}u];
  let initialRate = maximumRate[maximumRateOffset];
  let stored = initialStorage[initialStorageOffset];
  let valid = initialRate < INVALID_DEPTH && isNonnegative(stored) &&
    isFiniteValue(duration) && duration >= MINIMUM_DURATION &&
    isFiniteValue(courant) && courant > 0.0 && courant <= 1.0 &&
    isNonnegative(settings[settingsOffset + ${SLOT.dryDepth}u]) &&
    isNonnegative(settings[settingsOffset + ${SLOT.rainfallRate}u]) &&
    isNonnegative(settings[settingsOffset + ${SLOT.manningRoughness}u]) &&
    isNonnegative(settings[settingsOffset + ${SLOT.infiltrationRate}u]);
  control[controlOffset + LAST_STEP] = 0.0;
  control[controlOffset + ELAPSED] = 0.0;
  control[controlOffset + ELAPSED_REMAINDER] = 0.0;
  control[controlOffset + STEPS] = 0.0;
  control[controlOffset + FAILURE] = select(NUMERICAL_FAILURE, 0.0, valid);
  control[controlOffset + TRIAL_STEP] = 0.0;
  control[controlOffset + RUNNING] = 0.0;
  control[controlOffset + REJECTIONS] = 0.0;
  control[controlOffset + STEP_REJECTIONS] = 0.0;
  control[controlOffset + RETRY_LIMIT] = 0.0;
  control[controlOffset + TERMINAL_CFL] = 0.0;
  control[controlOffset + MINIMUM_DURATION_REACHED] = 0.0;
  acceptedSummary[acceptedSummaryOffset] = stored;
  for (var field = 1u; field < SUMMARY_WORDS; field++) {
    acceptedSummary[acceptedSummaryOffset + field] = 0.0;
  }
  if (valid && REQUESTED_STEPS != 0u && ATTEMPT_BUDGET != 0u) {
    control[controlOffset + RUNNING] = 1.0;
    ${arm}
  } else {
    ${disarm}
  }
`;
}

export function getShallowWaterSelectDuration(fixed: boolean, disarm: string): string {
  return /* wgsl */ `
  if (control[controlOffset + RUNNING] == 0.0 ||
      control[controlOffset + STEP_REJECTIONS] != 0.0) { return; }
  let estimatedRate = maximumRate[maximumRateOffset];
  var duration = settings[settingsOffset + ${SLOT.timeStep}u];
  ${
    fixed
      ? ''
      : `
  if (estimatedRate > 0.0) {
    duration = min(duration, settings[settingsOffset + ${SLOT.courantFactor}u] / estimatedRate);
  }`
  }
  if (estimatedRate >= INVALID_DEPTH || !isFiniteValue(duration) || duration < MINIMUM_DURATION) {
    control[controlOffset + RUNNING] = 0.0;
    control[controlOffset + MINIMUM_DURATION_REACHED] = select(0.0, 1.0, duration < MINIMUM_DURATION);
    ${disarm}
    return;
  }
  control[controlOffset + TRIAL_STEP] = duration;
`;
}

export const SHALLOW_WATER_PREDICT_WGSL = /* wgsl */ `
fn minmod(first: vec3<f32>, second: vec3<f32>) -> vec3<f32> {
  return select(vec3<f32>(0.0), sign(first) * min(abs(first), abs(second)),
    sign(first) == sign(second));
}

fn surfaceIncrement(center: u32, neighbor: u32) -> f32 {
  let centerDepth = loadDepth(center);
  let neighborDepth = loadDepth(neighbor);
  let change = getRunoffDifference(neighborDepth.x, centerDepth.x);
  var surface = addRunoffChange(getBedDifference(center, neighbor), change.x);
  surface = addRunoffChange(surface, change.y);
  surface = addRunoffChange(surface, neighborDepth.y);
  surface = addRunoffChange(surface, -centerDepth.y);
  return surface.x + surface.y;
}

fn dryNeighbor(cell: u32, dryDepth: f32) -> bool {
  if (!isActive(cell)) { return false; }
  return !exceedsDryDepth(loadDepth(cell), dryDepth);
}

fn slope(cell: u32, previous: u32, following: u32, center: vec3<f32>) -> vec3<f32> {
  if (!isActive(previous) || !isActive(following)) { return vec3<f32>(0.0); }
  let before = loadCell(previous);
  let after = loadCell(following);
  let centerVelocity = cellVelocity(center, 0.0);
  // The bed is constant within this cell, so free-surface slopes are also its depth slopes.
  let backward = vec3<f32>(-surfaceIncrement(cell, previous), centerVelocity - cellVelocity(before, 0.0));
  let forward = vec3<f32>(surfaceIncrement(cell, following), cellVelocity(after, 0.0) - centerVelocity);
  return minmod(backward, forward);
}

fn reconstructEdge(depthWords: vec2<f32>, velocity: vec2<f32>, change: vec3<f32>) -> ShallowWaterEdge {
  let depth = addRunoffChange(depthWords, change.x);
  return ShallowWaterEdge(depth, (velocity + change.yz) * (depth.x + depth.y));
}

fn advanceEdge(edge: ShallowWaterEdge, change: vec3<f32>) -> ShallowWaterEdge {
  return ShallowWaterEdge(addRunoffChange(edge.depthWords, change.x), edge.momentum + change.yz);
}

fn isWetEdge(edge: ShallowWaterEdge, dryDepth: f32) -> bool {
  return exceedsDryDepth(edge.depthWords, dryDepth) && finiteVector(edgeConserved(edge));
}

fn writePrediction(cell: u32, side: u32, edge: ShallowWaterEdge) {
  let first = predictedOffset + PREDICTED_WORDS * cell + 4u * side;
  predicted[first] = edge.depthWords.x;
  predicted[first + 1u] = edge.depthWords.y;
  predicted[first + 2u] = edge.momentum.x;
  predicted[first + 3u] = edge.momentum.y;
}
`;

export const SHALLOW_WATER_PREDICT_BODY = /* wgsl */ `
  // Inactive cell edges are never gathered. Each active cell writes four independent edge states.
  if (!isActive(index)) { return; }
  let dryDepth = getDryDepth();
  let center = loadCell(index);
  let depthWords = loadDepth(index);
  let wetCenter = exceedsDryDepth(depthWords, dryDepth);
  let cellEdge = ShallowWaterEdge(depthWords, select(vec2<f32>(0.0), center.yz, wetCenter));
  var west = cellEdge;
  var east = cellEdge;
  var north = cellEdge;
  var south = cellEdge;
  let faces = getCellFaces(index);
  let westCell = getFaceCells(faces.x).x;
  let eastCell = getFaceCells(faces.y).y;
  let northCell = getFaceCells(faces.z).x;
  let southCell = getFaceCells(faces.w).y;
  if (wetCenter && !dryNeighbor(westCell, dryDepth) && !dryNeighbor(eastCell, dryDepth) &&
      !dryNeighbor(northCell, dryDepth) && !dryNeighbor(southCell, dryDepth)) {
    let columnSlope = slope(index, westCell, eastCell, center);
    let rowSlope = slope(index, northCell, southCell, center);
    // A stationary cell with flat free-surface reconstruction has no Hancock update.
    // Evaluating the flux differences can contract one pressure product into a subtraction.
    let stationary = all(center.yz == vec2f(0.0)) && all(columnSlope == vec3f(0.0)) &&
      all(rowSlope == vec3f(0.0));
    let velocity = cellVelocity(center, 0.0);
    let westEdge = reconstructEdge(depthWords, velocity, -0.5 * columnSlope);
    let eastEdge = reconstructEdge(depthWords, velocity, 0.5 * columnSlope);
    let northEdge = reconstructEdge(depthWords, velocity, -0.5 * rowSlope);
    let southEdge = reconstructEdge(depthWords, velocity, 0.5 * rowSlope);
    if (!stationary && isWetEdge(westEdge, dryDepth) && isWetEdge(eastEdge, dryDepth) &&
        isWetEdge(northEdge, dryDepth) && isWetEdge(southEdge, dryDepth)) {
      let size = getGroundCellSize(index / WIDTH);
      let halfDuration = 0.5 * control[controlOffset + TRIAL_STEP];
      // Unsplit Hancock predictor. The cell's bed is constant at all four local edges.
      let columnDelta = physicalFlux(edgeConserved(eastEdge)) - physicalFlux(edgeConserved(westEdge));
      let rowDelta = physicalFlux(edgeConserved(southEdge).xzy) - physicalFlux(edgeConserved(northEdge).xzy);
      let change = -(halfDuration / size.x) * columnDelta - (halfDuration / size.y) * rowDelta.xzy;
      let predictedWest = advanceEdge(westEdge, change);
      let predictedEast = advanceEdge(eastEdge, change);
      let predictedNorth = advanceEdge(northEdge, change);
      let predictedSouth = advanceEdge(southEdge, change);
      if (isWetEdge(predictedWest, dryDepth) && isWetEdge(predictedEast, dryDepth) &&
          isWetEdge(predictedNorth, dryDepth) && isWetEdge(predictedSouth, dryDepth)) {
        west = predictedWest;
        east = predictedEast;
        north = predictedNorth;
        south = predictedSouth;
      }
    }
  }
  writePrediction(index, 0u, west);
  writePrediction(index, 1u, east);
  writePrediction(index, 2u, north);
  writePrediction(index, 3u, south);
`;

export const SHALLOW_WATER_RIEMANN_WGSL = /* wgsl */ `
fn readPrediction(cell: u32, side: u32) -> ShallowWaterEdge {
  let first = predictedOffset + PREDICTED_WORDS * cell + 4u * side;
  return ShallowWaterEdge(vec2<f32>(predicted[first], predicted[first + 1u]),
    vec2<f32>(predicted[first + 2u], predicted[first + 3u]));
}

fn cutToSill(depthWords: vec2<f32>, bedRise: vec2<f32>) -> vec2<f32> {
  let reduced = addRunoffChange(addRunoffChange(depthWords, -bedRise.x), -bedRise.y);
  return select(vec2<f32>(0.0), reduced, reduced.x > 0.0 || (reduced.x == 0.0 && reduced.y > 0.0));
}

fn faceState(depthWords: vec2<f32>, wetSide: vec3<f32>) -> vec3<f32> {
  let waterDepth = depthWords.x + depthWords.y;
  return vec3<f32>(waterDepth, select(vec2<f32>(0.0), wetSide.yz, waterDepth > 0.0));
}

fn pressureDifference(first: f32, second: f32) -> f32 {
  if (first == second) { return 0.0; }
  return ((0.5 * GRAVITY) * (first - second)) * (first + second);
}

// Toro's shallow-water HLLC contact. The normal equations have the same intermediate
// mass/normal-momentum flux as HLL. In the intermediate fan the contact upwinds the
// tangential velocity, with the sign of intermediate mass flux (h_star * contact speed).
// States contain depth and velocities in the normal/tangential basis. Applying
// the face cutoff again to a positive cut depth would discard its wet-side velocity.
fn hllc(first: vec3<f32>, second: vec3<f32>) -> vec4<f32> {
  if (first.x == 0.0 && second.x == 0.0) { return vec4<f32>(0.0); }
  let firstVelocity = first.yz;
  let secondVelocity = second.yz;
  let firstWave = waveSpeed(first.x);
  let secondWave = waveSpeed(second.x);
  // Einfeldt/Vila-style outer bounds, including the exact wet-side head and dry-side
  // rarefaction tip for a wet/dry jump.
  var lower = min(firstVelocity.x - firstWave, secondVelocity.x - 2.0 * secondWave + firstWave);
  var upper = max(secondVelocity.x + secondWave, firstVelocity.x + 2.0 * firstWave - secondWave);
  if (first.x == 0.0) {
    lower = secondVelocity.x - 2.0 * secondWave;
    upper = secondVelocity.x + secondWave;
  } else if (second.x == 0.0) {
    lower = firstVelocity.x - firstWave;
    upper = firstVelocity.x + 2.0 * firstWave;
  }
  let signal = max(abs(lower), abs(upper));
  let firstFlux = fluxFromVelocity(first.x, firstVelocity);
  let secondFlux = fluxFromVelocity(second.x, secondVelocity);
  if (lower >= 0.0) { return vec4<f32>(firstFlux, signal); }
  if (upper <= 0.0) { return vec4<f32>(secondFlux, signal); }
  var normal = firstFlux.xy;
  if (first.x != second.x || firstVelocity.x != secondVelocity.x) {
    let firstWeight = upper / (upper - lower);
    let secondWeight = -lower / (upper - lower);
    let firstMomentum = first.x * firstVelocity.x;
    let secondMomentum = second.x * secondVelocity.x;
    normal = firstWeight * firstFlux.xy + secondWeight * secondFlux.xy +
      (lower * firstWeight) * vec2<f32>(second.x - first.x, secondMomentum - firstMomentum);
  }
  let tangent = normal.x * select(secondVelocity.y, firstVelocity.y, normal.x >= 0.0);
  return vec4<f32>(normal, tangent, signal);
}
`;

export function getShallowWaterFaceBody(open: boolean): string {
  return /* wgsl */ `
  let base = trialFacesOffset + FACE_WORDS * index;
  let cells = getFaceCells(index);
  let firstActive = isActive(cells.x);
  let secondActive = isActive(cells.y);
  for (var word = 0u; word < FACE_WORDS; word++) { trialFaces[base + word] = 0.0; }
  if (!firstActive && !secondActive) { return; }
  let columnFace = index < COLUMN_FACE_COUNT;
  let dryDepth = getDryDepth();
  let firstSide = select(3u, 1u, columnFace);
  let secondSide = select(2u, 0u, columnFace);
  let empty = ShallowWaterEdge(vec2<f32>(0.0), vec2<f32>(0.0));
  var first = empty;
  var second = empty;
  var firstMean = 0.0;
  var secondMean = 0.0;
  if (firstActive) {
    first = readPrediction(cells.x, firstSide);
    firstMean = loadCell(cells.x).x;
  }
  if (secondActive) {
    second = readPrediction(cells.y, secondSide);
    secondMean = loadCell(cells.y).x;
  }
  var firstCut = first.depthWords;
  var secondCut = second.depthWords;
  if (firstActive && secondActive) {
    let rise = getBedDifference(cells.x, cells.y);
    if (!isFiniteValue(rise.x) || !isFiniteValue(rise.y)) {
      trialFaces[base + 4u] = getQuietNaN();
      return;
    }
    if (rise.x > 0.0 || (rise.x == 0.0 && rise.y > 0.0)) {
      firstCut = cutToSill(first.depthWords, rise);
    } else {
      secondCut = cutToSill(second.depthWords, -rise);
    }
  }
  let firstVelocity = cellVelocity(edgeConserved(first), 0.0);
  let secondVelocity = cellVelocity(edgeConserved(second), 0.0);
  let firstUncut = normalOrder(vec3<f32>(edgeDepth(first), firstVelocity), columnFace);
  let secondUncut = normalOrder(vec3<f32>(edgeDepth(second), secondVelocity), columnFace);
  let wall = !(firstActive && secondActive) && (!${open} || (cells.x != NO_CELL && cells.y != NO_CELL));
  let conducts = !wall && (exceedsDryDepth(firstCut, dryDepth) || exceedsDryDepth(secondCut, dryDepth));
  var flux = vec4<f32>(0.0);
  var firstPressureAnomaly = 0.0;
  var secondPressureAnomaly = 0.0;
  if (conducts) {
    let firstState = faceState(firstCut, firstUncut);
    let secondState = faceState(secondCut, secondUncut);
    flux = hllc(firstState, secondState);
    // Equal cut depths at rest have the same hydrostatic pressure on both sides.
    if (firstState.x != secondState.x || firstState.y != 0.0 || secondState.y != 0.0) {
      firstPressureAnomaly = flux.y - pressure(firstState.x);
      secondPressureAnomaly = flux.y - pressure(secondState.x);
    }
  } else {
    // A closed or cutoff face has no exchange. Each side feels its own reflected pressure.
    let reflection = vec3<f32>(1.0, -1.0, 1.0);
    let firstWall = hllc(firstUncut, firstUncut * reflection);
    let secondWall = hllc(secondUncut * reflection, secondUncut);
    flux.w = max(firstWall.w, secondWall.w);
    if (firstUncut.y != 0.0 || !isFiniteValue(firstWall.y)) {
      firstPressureAnomaly = firstWall.y - pressure(firstUncut.x);
    }
    if (secondUncut.y != 0.0 || !isFiniteValue(secondWall.y)) {
      secondPressureAnomaly = secondWall.y - pressure(secondUncut.x);
    }
  }
  let faceWidth = getFaceGeometry(index, cells).x;
  let permitted = conducts && (cells.x != NO_CELL || flux.x <= 0.0) &&
    (cells.y != NO_CELL || flux.x >= 0.0);
  // Audusse hydrostatic pressure correction, in anomaly form relative to each cell
  // mean. Constant pressure has zero gradient, even where row face lengths differ.
  let firstNormal = firstPressureAnomaly + pressureDifference(firstUncut.x, firstMean);
  let secondNormal = secondPressureAnomaly + pressureDifference(secondUncut.x, secondMean);
  let water = select(0.0, flux.x * faceWidth, permitted);
  let tangent = select(0.0, flux.z * faceWidth, permitted);
  let writtenFirst = select(0.0, firstNormal * faceWidth, firstActive);
  let writtenSecond = select(0.0, secondNormal * faceWidth, secondActive);
  let speedMeasure = flux.w * faceWidth;
  let usable = finiteFaces(flux) && finiteFaces(vec4<f32>(water, tangent, writtenFirst, writtenSecond)) &&
    isNonnegative(faceWidth) && isNonnegative(speedMeasure);
  trialFaces[base] = water;
  trialFaces[base + 1u] = writtenFirst;
  trialFaces[base + 2u] = writtenSecond;
  trialFaces[base + 3u] = tangent;
  trialFaces[base + 4u] = select(getQuietNaN(), speedMeasure, usable);
`;
}

export const SHALLOW_WATER_PROJECT_WGSL = /* wgsl */ `
fn loadFaceComponent(faces: vec4<u32>, field: u32) -> vec4<f32> {
  let words = vec4<u32>(trialFacesOffset + field) + FACE_WORDS * faces;
  return vec4<f32>(trialFaces[words.x], trialFaces[words.y], trialFaces[words.z], trialFaces[words.w]);
}
`;

export const SHALLOW_WATER_PROJECT_BODY = /* wgsl */ `
  let next = tentativeOffset + TRIAL_WORDS * index;
  for (var word = 0u; word < TRIAL_WORDS; word++) { tentative[next + word] = 0.0; }
  if (!isActive(index)) { return; }
  let duration = control[controlOffset + TRIAL_STEP];
  let cell = loadCell(index);
  let depthWords = loadDepth(index);
  let row = index / WIDTH;
  let column = index % WIDTH;
  let size = getGroundCellSize(row);
  let area = size.x * size.y;
  let faces = getCellFaces(index);
  let signals = loadFaceComponent(faces, 4u);
  let faceRate = (max(signals.x, signals.y) + max(signals.z, signals.w)) / area;
  let rate = max(faceRate, cellRate(cell, size));
  let discharge = loadFaceComponent(faces, 0u);
  let moved = duration * discharge * vec4<f32>(-1.0, 1.0, -1.0, 1.0);
  let movedDepth = moved / area;
  let transport = addRunoffFaceChanges(depthWords, -movedDepth);
  let transportDepth = transport.x + transport.y;
  let maxMovedDepth = max(max(abs(movedDepth.x), abs(movedDepth.y)), max(abs(movedDepth.z), abs(movedDepth.w)));
  let roundoff = 9.5367431640625e-7 * max(cell.x, maxMovedDepth);
  let transportUsable = isFiniteValue(transportDepth) && transportDepth >= -roundoff;
  let nonnegativeTransport = select(vec2<f32>(0.0), transport, transportDepth >= 0.0);

  // The mass flux has one owner per face. The normal momentum contribution is side-specific
  // because its pressure correction is the cell's discrete bed source.
  let firstNormal = loadFaceComponent(faces, 1u);
  let secondNormal = loadFaceComponent(faces, 2u);
  let tangent = loadFaceComponent(faces, 3u);
  let columnFlux = (firstNormal.y - secondNormal.x) + (tangent.w - tangent.z);
  let rowFlux = (tangent.y - tangent.x) + (firstNormal.w - secondNormal.z);
  let initialMomentum = select(vec2<f32>(0.0), cell.yz, cell.x > getDryDepth());
  var momentumAfter = initialMomentum - (duration / area) * vec2<f32>(columnFlux, rowFlux);
  let momentumUsable = isFiniteValue(momentumAfter.x) && isFiniteValue(momentumAfter.y);

  let forcingBase = forcingOffset + 3u * index;
  let rain = duration * forcing[forcingBase];
  let supplied = addRunoffChange(nonnegativeTransport, rain);
  let capacity = duration * forcing[forcingBase + 2u];
  let absorbsSupply = capacity > supplied.x || (capacity == supplied.x && supplied.y <= 0.0);
  let infiltration = select(vec2<f32>(capacity, 0.0), supplied, absorbsSupply);
  var updated = addRunoffChange(supplied, -infiltration.x);
  updated = addRunoffChange(updated, -infiltration.y);
  let updatedDepth = updated.x + updated.y;
  if (updatedDepth <= getDryDepth()) {
    momentumAfter = vec2<f32>(0.0);
  } else {
    if (infiltration.x != 0.0 || infiltration.y != 0.0) {
      momentumAfter *= min(1.0, updatedDepth / (supplied.x + supplied.y));
    }
    let roughness = forcing[forcingBase + 1u];
    if (roughness > 0.0 && any(momentumAfter != vec2<f32>(0.0))) {
      let speed = speedMagnitude(momentumAfter / updatedDepth);
      let drag = (GRAVITY * duration * roughness * roughness * speed) / pow(updatedDepth, 4.0 / 3.0);
      // A nonfinite drag is a refused trial rather than a silently zeroed velocity.
      if (!isNonnegative(drag)) {
        tentative[next + 9u] = NUMERICAL_FAILURE;
        return;
      }
      momentumAfter /= 1.0 + drag;
    }
  }

  let outerVolumes = max(vec4<f32>(0.0), vec4<f32>(
    select(0.0, moved.x, column == 0u), select(0.0, moved.y, column + 1u == WIDTH),
    select(0.0, moved.z, row == 0u), select(0.0, moved.w, row + 1u == HEIGHT)
  ));
  let outflow = addRunoffFaceChanges(vec2<f32>(0.0), outerVolumes);
  var storageChange = addRunoffChange(updated, -depthWords.x);
  storageChange = addRunoffChange(storageChange, -depthWords.y);
  var residual = addRunoffChange(storageChange * area, -rain * area);
  residual = addRunoffChange(residual, infiltration.x * area);
  residual = addRunoffChange(residual, infiltration.y * area);
  residual = addRunoffFaceChanges(residual, moved);
  let oldHistory = accepted[acceptedOffset + CELL_WORDS * index + 4u];
  tentative[next] = updated.x;
  tentative[next + 1u] = updated.y;
  tentative[next + 2u] = momentumAfter.x;
  tentative[next + 3u] = momentumAfter.y;
  tentative[next + 4u] = max(oldHistory, max(cell.x, updatedDepth));
  tentative[next + 5u] = rain * area;
  tentative[next + 6u] = getStorageVolume(infiltration, area);
  tentative[next + 7u] = outflow.x + outflow.y;
  tentative[next + 8u] = residual.x + residual.y;

  let updatedState = vec3<f32>(updatedDepth, momentumAfter);
  let updatedRate = cellRate(updatedState, size);
  let usable = transportUsable && momentumUsable && finiteFaces(signals) && finiteFaces(moved) &&
    isNonnegative(rate) && isNonnegative(updated.x) && isNonnegative(updatedDepth) &&
    isNonnegative(rain) && isNonnegative(capacity) &&
    isNonnegative(getStorageVolume(updated, area)) &&
    isNonnegative(updatedRate) && updatedRate < INVALID_DEPTH &&
    isNonnegative(speedMagnitude(cellVelocity(updatedState, getDryDepth())));
  let unsafeCfl = rate > 0.0 && duration > settings[settingsOffset + ${SLOT.courantFactor}u] / rate;
  tentative[next + 9u] = select(NUMERICAL_FAILURE, select(0.0, CFL_FAILURE, unsafeCfl), usable);
`;

export const SHALLOW_WATER_TRIAL_LEDGER_BODY = /* wgsl */ `
  let next = tentativeOffset + TRIAL_WORDS * index;
  let account = LEDGER_WORDS * index;
  var usable = true;
  for (var field = 0u; field < 4u; field++) {
    let word = account + 2u * field;
    let previous = vec2<f32>(ledger[ledgerOffset + word], ledger[ledgerOffset + word + 1u]);
    let total = addRunoffChange(previous, tentative[next + 5u + field]);
    nextLedger[nextLedgerOffset + word] = total.x;
    nextLedger[nextLedgerOffset + word + 1u] = total.y;
    usable = usable && isFiniteValue(total.x) && isFiniteValue(total.y) && (field == 3u || total.x >= 0.0);
  }
  if (!usable) { tentative[next + 9u] = NUMERICAL_FAILURE; }
`;

export function getShallowWaterDecision(
  fixed: boolean,
  disarmTrials: string,
  armCommit: string,
  disarmCommit: string
): string {
  return /* wgsl */ `
  ${disarmCommit}
  if (control[controlOffset + RUNNING] == 0.0) { return; }
  let duration = control[controlOffset + TRIAL_STEP];
  let elapsed = addRunoffChange(
    vec2<f32>(control[controlOffset + ELAPSED], control[controlOffset + ELAPSED_REMAINDER]), duration
  );
  var refusal = maximumCode[maximumCodeOffset];
  if (!isNonnegative(elapsed.x + elapsed.y)) { refusal = NUMERICAL_FAILURE; }
  for (var field = 0u; field < SUMMARY_WORDS; field++) {
    let value = summary[summaryOffset + field];
    if (!isFiniteValue(value) || (field != SUMMARY_WORDS - 1u && value < 0.0)) {
      refusal = NUMERICAL_FAILURE;
    }
  }
  if (refusal == 0.0) {
    control[controlOffset + LAST_STEP] = duration;
    control[controlOffset + ELAPSED] = elapsed.x;
    control[controlOffset + ELAPSED_REMAINDER] = elapsed.y;
    control[controlOffset + STEPS] += 1.0;
    control[controlOffset + STEP_REJECTIONS] = 0.0;
    for (var field = 0u; field < SUMMARY_WORDS; field++) {
      acceptedSummary[acceptedSummaryOffset + field] = summary[summaryOffset + field];
    }
    ${armCommit}
    if (control[controlOffset + STEPS] == f32(REQUESTED_STEPS)) {
      control[controlOffset + RUNNING] = 0.0;
      ${disarmTrials}
    }
    return;
  }

  control[controlOffset + REJECTIONS] += 1.0;
  let rejectedHere = control[controlOffset + STEP_REJECTIONS] + 1.0;
  control[controlOffset + STEP_REJECTIONS] = rejectedHere;
  let attempts = control[controlOffset + STEPS] + control[controlOffset + REJECTIONS];
  let retryLimit = ${fixed ? 'false' : 'rejectedHere > f32(MAXIMUM_RETRIES)'};
  let budgetReached = attempts >= f32(ATTEMPT_BUDGET);
  let durationLimit = !${fixed} && !retryLimit && !budgetReached && duration < 2.0 * MINIMUM_DURATION;
  if (${fixed} || retryLimit || budgetReached || durationLimit) {
    control[controlOffset + RUNNING] = 0.0;
    control[controlOffset + RETRY_LIMIT] = select(0.0, 1.0, retryLimit);
    control[controlOffset + TERMINAL_CFL] = select(0.0, 1.0, refusal == CFL_FAILURE);
    control[controlOffset + MINIMUM_DURATION_REACHED] = select(0.0, 1.0, durationLimit);
    ${disarmTrials}
  } else {
    control[controlOffset + TRIAL_STEP] = 0.5 * duration;
  }
`;
}

export const SHALLOW_WATER_COMMIT_CELLS_BODY = /* wgsl */ `
  let next = tentativeOffset + TRIAL_WORDS * index;
  let current = acceptedOffset + CELL_WORDS * index;
  for (var word = 0u; word < CELL_WORDS; word++) {
    accepted[current + word] = tentative[next + word];
  }
  let account = LEDGER_WORDS * index;
  for (var word = 0u; word < LEDGER_WORDS; word++) {
    ledger[ledgerOffset + account + word] = nextLedger[nextLedgerOffset + account + word];
  }
`;
