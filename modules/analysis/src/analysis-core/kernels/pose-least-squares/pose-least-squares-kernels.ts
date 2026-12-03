// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COMPENSATED_SUM_WGSL} from '../compensated-sum-wgsl';
import {DENSE_SOLVE_STATUS_WGSL, getDenseCholeskyWGSL} from '../dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../wgsl-common';
import {
  FLOAT32_MINIMUM_NORMAL,
  POSE_DAMPING_RESTART,
  POSE_LEAST_SQUARES_FLAGS,
  POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS,
  POSE_MAXIMUM_DAMPING,
  POSE_MAXIMUM_OBSERVATION_LOSS,
  POSE_RANK_TOLERANCE
} from './pose-least-squares-parameters';

/** @internal Weighted normal equations and rank-first solve for local six-component pose residuals. */
export const POSE_NORMAL_EQUATIONS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${DENSE_SOLVE_STATUS_WGSL}
${getDenseCholeskyWGSL(6)}

fn addPoseResidual(
  gram: ptr<function, array<f32, 36>>,
  right: ptr<function, array<f32, 6>>,
  jacobian: array<f32, 6>,
  residual: f32,
  rootWeight: f32
) {
  var weighted: array<f32, 6>;
  for (var component = 0u; component < 6u; component++) {
    weighted[component] = rootWeight * jacobian[component];
  }
  let weightedResidual = rootWeight * residual;
  // Registration convention: form the lower triangle, with the negative objective gradient
  // on the right. The Jacobian differentiates prediction; residual is prediction - observation.
  for (var row = 0u; row < 6u; row++) {
    (*right)[row] -= weighted[row] * weightedResidual;
    for (var column = 0u; column <= row; column++) {
      (*gram)[row * 6u + column] += weighted[row] * weighted[column];
    }
  }
}

fn solvePoseNormalEquations(
  gram: ptr<function, array<f32, 36>>,
  right: ptr<function, array<f32, 6>>,
  dampingValue: f32
) -> u32 {
  var factor = *gram;
  var rank = factorDenseCholesky_6(&factor, 6u, true, ${POSE_RANK_TOLERANCE});
  if (rank.status != DENSE_SOLVE_OK) { return rank.status; }
  // Damping must follow the undamped rank check. Reuse its factor for a Gauss–Newton step.
  if (dampingValue > 0.0) {
    factor = *gram;
    for (var row = 0u; row < 6u; row++) {
      factor[row * 7u] *= 1.0 + dampingValue;
    }
    rank = factorDenseCholesky_6(&factor, 6u, true, 0.0);
    if (rank.status != DENSE_SOLVE_OK) { return DENSE_SOLVE_NONFINITE; }
  }
  if (!solveDenseCholesky_6(&factor, &rank, right)) { return DENSE_SOLVE_NONFINITE; }
  return DENSE_SOLVE_OK;
}
`;

export const POSE_LEAST_SQUARES_DECLARATIONS = /* wgsl */ `
override OBSERVATION_COUNT: u32;
const MAXIMUM_OBSERVATION_LOSS: f32 = ${POSE_MAXIMUM_OBSERVATION_LOSS};
${GET_NAN_WGSL}
${POSE_NORMAL_EQUATIONS_WGSL}
${COMPENSATED_SUM_WGSL}

fn loadCameraPosition(row: u32) -> vec3f {
  let first = cameraPositionsOffset + row * 3u;
  return vec3f(cameraPositions[first], cameraPositions[first + 1u], cameraPositions[first + 2u]);
}

fn loadObservation(row: u32) -> vec2f {
  let first = observationsOffset + row * 2u;
  return vec2f(observations[first], observations[first + 1u]);
}

fn finitePosition(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}

fn getResidualRadius(residual: vec2f) -> f32 {
  if (!isFiniteValue(residual.x) || !isFiniteValue(residual.y)) { return getNaN(); }
  let scale = max(abs(residual.x), abs(residual.y));
  // Keep the divisor within WGSL's specified float32 division range. Subnormal radii
  // always give zero float32 loss, and axial residuals need no square root.
  if (scale > 0x1p126) { return getNaN(); }
  if (scale < 0x1p-126 || residual.x == 0.0 || residual.y == 0.0) { return scale; }
  return scale * length(residual / scale);
}

fn getPoseLoss(radius: f32, huberScale: f32) -> f32 {
  var first = 0.5 * radius;
  var second = radius;
  if (huberScale > 0.0 && radius > huberScale) {
    first = huberScale;
    second = radius - 0.5 * huberScale;
  }
  // Guard the multiplication itself. The factor of two leaves room for division rounding;
  // the product check sets the published limit. At most 64 admitted terms of 2^120 fit
  // in a finite float32 total, also leaving headroom for the rounding corrections.
  if (first > 1.0 && second > MAXIMUM_OBSERVATION_LOSS / (0.5 * first)) { return getNaN(); }
  let loss = first * second;
  if (loss > MAXIMUM_OBSERVATION_LOSS) { return getNaN(); }
  return loss;
}

// Returns the trial objective and the sum of trial-minus-current loss changes.
fn getTrialObjectives(
  firstObservation: u32,
  angular: vec3f,
  translation: vec3f,
  minimumDepth: f32,
  huberScale: f32,
  currentLosses: ptr<function, array<f32, ${POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS}>>
) -> vec2f {
  // Local left retraction: Exp(angular) * position + translation.
  let angularScale = max(max(abs(angular.x), abs(angular.y)), abs(angular.z));
  var axis = vec3f(0.0);
  var sine = 0.0;
  var versine = 0.0;
  if (angularScale > 0.0) {
    let scaled = angular / angularScale;
    let scaledLength = length(scaled);
    let angle = angularScale * scaledLength;
    if (!isFiniteValue(angle)) { return vec2f(getNaN()); }
    axis = scaled / scaledLength;
    sine = sin(angle);
    let halfSine = sin(0.5 * angle);
    versine = 2.0 * halfSine * halfSine;
  }
  var objective = vec2f(0.0);
  var lossChange = vec2f(0.0);
  for (var slot = 0u; slot < OBSERVATION_COUNT; slot++) {
    let row = firstObservation + slot;
    if (mask[maskOffset + row] == 0u) { continue; }
    let position = loadCameraPosition(row);
    let crossPosition = cross(axis, position);
    let moved = position + sine * crossPosition + versine * cross(axis, crossPosition) + translation;
    if (!finitePosition(moved) || !(moved.z > minimumDepth)) { return vec2f(getNaN()); }
    let radius = getResidualRadius(moved.xy / moved.z - loadObservation(row));
    if (!isFiniteValue(radius)) { return vec2f(getNaN()); }
    let loss = getPoseLoss(radius, huberScale);
    if (!isFiniteValue(loss)) { return vec2f(getNaN()); }
    let previousLoss = (*currentLosses)[slot];
    let difference = loss - previousLoss;
    addCompensated(&objective, loss);
    addCompensated(&lossChange, difference);
    addCompensated(&lossChange, getAdditionRoundingError(loss, -previousLoss, difference));
  }
  return vec2f(getCompensated(objective), getCompensated(lossChange));
}
`;

export const POSE_LEAST_SQUARES_BODY = /* wgsl */ `
let firstStep = stepOffset + index * 6u;
let firstDiagnostic = diagnosticsOffset + index * 4u;
let flagIndex = flagsOffset + index;
let firstObservation = index * OBSERVATION_COUNT;
for (var component = 0u; component < 6u; component++) { step[firstStep + component] = 0.0; }
for (var component = 0u; component < 4u; component++) {
  diagnostics[firstDiagnostic + component] = getNaN();
}
flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.INVALID_INPUT}u;

// Read raw words so even devices that flush subnormal floats can reject a subnormal scale.
let huberBits = parameters[parametersOffset];
let huberMagnitude = huberBits & 0x7fffffffu;
if (huberMagnitude != 0u && (huberBits < 0x00800000u || huberBits >= 0x7f800000u)) {
  return;
}
let huberScale = bitcast<f32>(huberBits);
let minimumDepth = bitcast<f32>(parameters[parametersOffset + 1u]);
let minimumDamping = bitcast<f32>(parameters[parametersOffset + 2u]);
let maximumDamping = bitcast<f32>(parameters[parametersOffset + 3u]);
let inputDamping = damping[dampingOffset + index];
if (
  !isFiniteValue(minimumDepth) || !(minimumDepth >= ${FLOAT32_MINIMUM_NORMAL}) ||
  !isFiniteValue(minimumDamping) || !(minimumDamping >= 0.0) ||
  !isFiniteValue(maximumDamping) || !(maximumDamping >= minimumDamping) ||
  !(maximumDamping <= ${POSE_MAXIMUM_DAMPING}.0) ||
  !isFiniteValue(inputDamping) || !(inputDamping >= 0.0)
) { return; }
let dampingValue = clamp(inputDamping, minimumDamping, maximumDamping);
diagnostics[firstDiagnostic + 3u] = dampingValue;

var gram: array<f32, 36>;
var right: array<f32, 6>;
var currentLosses: array<f32, ${POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS}>;
var objectiveSum = vec2f(0.0);
var observationCount = 0u;
for (var slot = 0u; slot < OBSERVATION_COUNT; slot++) {
  let row = firstObservation + slot;
  if (mask[maskOffset + row] == 0u) { continue; }
  let position = loadCameraPosition(row);
  let observation = loadObservation(row);
  if (!finitePosition(position) || !(position.z > minimumDepth) ||
    !isFiniteValue(observation.x) || !isFiniteValue(observation.y)) { return; }

  let normalized = position.xy / position.z;
  let residual = normalized - observation;
  let radius = getResidualRadius(residual);
  if (!isFiniteValue(radius)) {
    flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.NUMERICAL_FAILURE}u;
    return;
  }
  let loss = getPoseLoss(radius, huberScale);
  if (!isFiniteValue(loss)) {
    flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.NUMERICAL_FAILURE}u;
    return;
  }
  currentLosses[slot] = loss;
  addCompensated(&objectiveSum, loss);
  var rootWeight = 1.0;
  if (huberScale > 0.0 && radius > huberScale) {
    // Square-root the ratio without first underflowing a small positive weight to zero.
    rootWeight = sqrt(huberScale) / sqrt(radius);
  }
  let inverseDepth = 1.0 / position.z;
  let first = normalized.x;
  let second = normalized.y;
  let mixed = first * second;
  // d projection / d(angular, translation). At zero, d position = angular x position + translation.
  addPoseResidual(&gram, &right, array<f32, 6>(
    -mixed, 1.0 + first * first, -second, inverseDepth, 0.0, -first * inverseDepth
  ), residual.x, rootWeight);
  addPoseResidual(&gram, &right, array<f32, 6>(
    -1.0 - second * second, mixed, first, 0.0, inverseDepth, -second * inverseDepth
  ), residual.y, rootWeight);
  observationCount++;
}
let objective = getCompensated(objectiveSum);
diagnostics[firstDiagnostic] = objective;
diagnostics[firstDiagnostic + 2u] = objective;
if (observationCount < 3u) {
  flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.RANK_DEFICIENT}u;
  return;
}
var stationary = true;
for (var component = 0u; component < 6u; component++) {
  if (!isFiniteValue(right[component])) {
    flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.NUMERICAL_FAILURE}u;
    return;
  }
  stationary = stationary && right[component] == 0.0;
}
let solveStatus = solvePoseNormalEquations(&gram, &right, dampingValue);
if (solveStatus != DENSE_SOLVE_OK) {
  flags[flagIndex] = select(
    ${POSE_LEAST_SQUARES_FLAGS.RANK_DEFICIENT}u, ${POSE_LEAST_SQUARES_FLAGS.NUMERICAL_FAILURE}u,
    solveStatus == DENSE_SOLVE_NONFINITE
  );
  return;
}
flags[flagIndex] = ${POSE_LEAST_SQUARES_FLAGS.VALID}u;
if (stationary) {
  flags[flagIndex] |= ${POSE_LEAST_SQUARES_FLAGS.STATIONARY}u;
  return;
}

let trial = getTrialObjectives(
  firstObservation, vec3f(right[0], right[1], right[2]), vec3f(right[3], right[4], right[5]),
  minimumDepth, huberScale, &currentLosses
);
if (isFiniteValue(trial.x)) {
  diagnostics[firstDiagnostic + 1u] = trial.x;
  if (trial.y < 0.0) {
    for (var component = 0u; component < 6u; component++) {
      step[firstStep + component] = right[component];
    }
    diagnostics[firstDiagnostic + 2u] = trial.x;
    diagnostics[firstDiagnostic + 3u] = max(minimumDamping, 0.5 * dampingValue);
    flags[flagIndex] |= ${POSE_LEAST_SQUARES_FLAGS.ACCEPTED_STEP}u;
    return;
  }
} else {
  flags[flagIndex] |= ${POSE_LEAST_SQUARES_FLAGS.TRIAL_INVALID}u;
}
let increasedDamping = select(4.0 * dampingValue, ${POSE_DAMPING_RESTART}, dampingValue == 0.0);
let nextDamping = min(maximumDamping, increasedDamping);
diagnostics[firstDiagnostic + 3u] = nextDamping;
if (nextDamping == maximumDamping) {
  flags[flagIndex] |= ${POSE_LEAST_SQUARES_FLAGS.DAMPING_LIMIT_REACHED}u;
}
`;
