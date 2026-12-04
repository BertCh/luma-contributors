// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DENSE_SOLVE_STATUS_WGSL,
  getDenseLUWGSL
} from '../../analysis-core/kernels/dense-solve-wgsl';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getPerFramePredictionCovarianceWGSL,
  MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE
} from '../spatial-interpolation/prediction-covariance';
import {MINIMUM_NORMAL_FLOAT32} from './variance-reduction-parameters';

/** Position accessors use the scalar storage bindings emitted by createWGSLKernelNode. */
export const DESIGN_OBSERVATION_WGSL = /* wgsl */ `
fn readObservation(row: u32) -> vec2f {
  let offset = observationsOffset + 2u * row;
  return vec2f(observations[offset], observations[offset + 1u]);
}
`;

export const DESIGN_CANDIDATE_WGSL = /* wgsl */ `
fn readCandidate(row: u32) -> vec2f {
  let offset = candidatesOffset + 2u * row;
  return vec2f(candidates[offset], candidates[offset + 1u]);
}
`;

export const DESIGN_POSITION_WGSL =
  DESIGN_CANDIDATE_WGSL +
  /* wgsl */ `
fn readDesignPosition(row: u32) -> vec2f {
  if (row < CANDIDATE_COUNT) { return readCandidate(row); }
  let offset = targetsOffset + 2u * (row - CANDIDATE_COUNT);
  return vec2f(targets[offset], targets[offset + 1u]);
}
`;

export const DESIGN_MEASUREMENT_WGSL = /* wgsl */ `
fn hasMeasurementError() -> bool {
  return params[paramsOffset + 2u] == 1.0;
}
fn measurementErrorFraction() -> f32 {
  return params[paramsOffset + 1u];
}
`;

export const DESIGN_COVARIANCE_WGSL = /* wgsl */ `
${getPerFramePredictionCovarianceWGSL(1, 1)}
${DESIGN_MEASUREMENT_WGSL}
${ROUNDED_DIFFERENCE_WGSL}
const MINIMUM_NORMAL: f32 = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};
// At this scaled lag every supported correlation rounds to zero in float32.
const MAXIMUM_SCALED_LAG: f32 = 128.0;
fn validDesignParameters() -> bool {
  let varianceScale = params[paramsOffset];
  let model = covarianceStructures[0u];
  let errorFlag = params[paramsOffset + 2u];
  let errorFraction = measurementErrorFraction();
  if (!((errorFlag == 0.0 && errorFraction == 0.0) ||
        (errorFlag == 1.0 && errorFraction >= MINIMUM_NORMAL))) { return false; }
  // The validated flag is 0 or 1, so its significand field is zero. Preserve
  // the packed float32 sum order even when the compiler reassociates arithmetic.
  let runtimeZero = bitcast<u32>(errorFlag) & 0x007fffffu;
  let latentVariance = getRoundedDifference(model.y, -model.z, runtimeZero);
  let totalWord = bitcast<u32>(latentVariance + errorFraction);
  // These are the first and last float32 values within 4e-7 of one.
  return isFiniteValue(varianceScale) && varianceScale >= MINIMUM_NORMAL &&
    model.x == floor(model.x) && model.x <= ${MAXIMUM_PREDICTION_COVARIANCE_MODEL_CODE}.0 &&
    isFiniteValue(model.w) && model.w >= MINIMUM_NORMAL && latentVariance > 0.0 &&
    totalWord >= 0x3f7ffffau && totalWord <= 0x3f800003u;
}
fn processCovariance(first: vec2f, second: vec2f) -> f32 {
  let model = covarianceStructures[0u];
  // Scale before squaring to preserve small or large coordinates. When subtraction
  // overflows, the operands have opposite signs and subtracting after scaling is safe.
  let difference = first - second;
  var scaled = difference / model.w;
  if (!isFiniteValue(difference.x)) { scaled.x = first.x / model.w - second.x / model.w; }
  if (!isFiniteValue(difference.y)) { scaled.y = first.y / model.w - second.y / model.w; }
  let separation = min(length(min(abs(scaled), vec2f(MAXIMUM_SCALED_LAG))), MAXIMUM_SCALED_LAG);
  return model.z * covarianceCorrelation(u32(model.x), separation) +
    select(0.0, model.y, all(first == second));
}
`;

export function getDesignFactorKernel(matrixSize: number) {
  const denseSolve = getDenseLUWGSL(matrixSize);
  return {
    declarations: `${DENSE_SOLVE_STATUS_WGSL}
${denseSolve}
fn cacheObservationFactor() -> bool {
  if (OBSERVATION_COUNT == 0u) { return true; }
  var matrix: array<f32, ${matrixSize ** 2}>;
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    let first = readObservation(row);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      matrix[row * OBSERVATION_STRIDE + column] = processCovariance(first, readObservation(column)) +
        select(0.0, measurementErrorFraction(), row == column);
    }
  }
  var factor = factorDenseLU_${matrixSize}(&matrix, OBSERVATION_COUNT, 0u, PIVOT_TOLERANCE, PIVOT_TOLERANCE);
  if (factor.status != DENSE_SOLVE_OK) { return false; }
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    observationFactor[observationFactorOffset + OBSERVATION_STRIDE * OBSERVATION_STRIDE + row] =
      f32(factor.pivots[row]);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      let entry = row * OBSERVATION_STRIDE + column;
      observationFactor[observationFactorOffset + entry] = matrix[entry];
    }
  }
  return true;
}
fn isFinitePosition(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}`,
    solveDeclarations: `${denseSolve}
fn solveCandidateCovariance(vector: ptr<function, array<f32, ${matrixSize}>>) -> bool {
  if (OBSERVATION_COUNT == 0u) { return true; }
  var matrix: array<f32, ${matrixSize ** 2}>;
  var factor: DenseLU_${matrixSize};
  factor.size = OBSERVATION_COUNT;
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    factor.rowScale[row] = 1.0;
    factor.columnScale[row] = 1.0;
    factor.pivots[row] = u32(observationFactor[observationFactorOffset + OBSERVATION_STRIDE * OBSERVATION_STRIDE + row]);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      let entry = row * OBSERVATION_STRIDE + column;
      matrix[entry] = observationFactor[observationFactorOffset + entry];
    }
  }
  return solveDenseLU_${matrixSize}(&matrix, &factor, vector);
}`,
    body: `
for (var row = 0u; row < CANDIDATE_COUNT; row++) {
  state[stateOffset + SELECTED_FLAGS + row] = 0u;
}
if (!loadCovarianceParameters() || !validDesignParameters()) { return; }
for (var row = 0u; row < OBSERVATION_COUNT; row++) {
  if (!isFinitePosition(readObservation(row))) { return; }
}
for (var row = 0u; row < DESIGN_POSITION_COUNT; row++) {
  if (!isFinitePosition(readDesignPosition(row))) { return; }
}
if (!cacheObservationFactor()) { return; }
state[stateOffset + VALIDITY] = 1u;`
  };
}

export const PROJECT_OBSERVATIONS_WGSL = /* wgsl */ `
if (!loadCovarianceParameters()) { return; }
let position = readDesignPosition(index);
var crossValues: array<f32, OBSERVATION_STRIDE>;
var known = false;
for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
  let observedPosition = readObservation(observation);
  let value = processCovariance(position, observedPosition);
  known = known || (!hasMeasurementError() && all(position == observedPosition));
  crossValues[observation] = value;
  projections[projectionsOffset + index * OBSERVATION_STRIDE + observation] = value;
}
projections[projectionsOffset + KNOWN_POSITIONS + index] = select(0.0, 1.0, known);
if (index >= CANDIDATE_COUNT || known) { return; }
let solved = solveCandidateCovariance(&crossValues);
for (var row = 0u; row < OBSERVATION_COUNT; row++) {
  projections[projectionsOffset + PROJECTED_CANDIDATES + index * OBSERVATION_STRIDE + row] =
    select(getNaN(), crossValues[row], solved);
}
`;

// Allow for several float32 roundings in each Schur term. These estimates track
// cancellation in the stored covariance rectangle, including in the pivot denominator.
export const SCHUR_ROUNDING_WGSL = /* wgsl */ `
const SCHUR_ROUNDING_ALLOWANCE: f32 = 4.76837158203125e-7;
`;

export const CONDITION_DESIGN_WGSL = /* wgsl */ `
if (!loadCovarianceParameters()) { return; }
let row = index / CANDIDATE_COUNT;
let column = index % CANDIDATE_COUNT;
if (projections[projectionsOffset + KNOWN_POSITIONS + row] != 0.0 ||
    projections[projectionsOffset + KNOWN_POSITIONS + column] != 0.0) {
  residual[residualOffset + index] = 0.0;
  residual[residualOffset + RESIDUAL_LENGTH + index] = 0.0;
  return;
}
// Calculate candidate-candidate entries in a consistent order on both sides of the diagonal.
let projectedColumn = min(row, column);
let rawRow = max(row, column);
var adjustment = 0.0;
var adjustmentMagnitude = 0.0;
for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
  let term = projections[projectionsOffset + rawRow * OBSERVATION_STRIDE + observation] *
    projections[projectionsOffset + PROJECTED_CANDIDATES + projectedColumn * OBSERVATION_STRIDE + observation];
  adjustment += term;
  adjustmentMagnitude += abs(term);
}
let prior = processCovariance(readDesignPosition(rawRow), readCandidate(projectedColumn));
let noise = select(0.0, measurementErrorFraction(), row == column);
let observedPrior = prior + noise;
residual[residualOffset + index] = observedPrior - adjustment;
residual[residualOffset + RESIDUAL_LENGTH + index] = select(
  SCHUR_ROUNDING_ALLOWANCE * (abs(observedPrior) + f32(OBSERVATION_COUNT) * adjustmentMagnitude),
  0.0, adjustmentMagnitude == 0.0
);
`;

export const SCORE_DESIGN_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${COMPENSATED_SUM_WGSL}
${DESIGN_CANDIDATE_WGSL}
${DESIGN_MEASUREMENT_WGSL}
// Components are the reported gain and the lower and upper estimates under cancellation.
fn getGain(candidate: u32) -> vec3f {
  if (state[stateOffset + VALIDITY] == 0u) { return vec3f(getNaN()); }
  if (state[stateOffset + SELECTED_FLAGS + candidate] != 0u ||
      projections[projectionsOffset + KNOWN_POSITIONS + candidate] != 0.0) { return vec3f(0.0); }
  if (!hasMeasurementError()) {
    let position = readCandidate(candidate);
    let iterations = state[stateOffset + ITERATION_COUNT];
    for (var selected = 0u; selected < iterations; selected++) {
      let picked = state[stateOffset + SELECTIONS + selected];
      if (all(position == readCandidate(picked))) { return vec3f(0.0); }
    }
  }
  let diagonal = residualOffset + candidate * CANDIDATE_COUNT + candidate;
  let pivot = residual[diagonal];
  let pivotError = residual[diagonal + RESIDUAL_LENGTH];
  // Exact coordinate duplicates were handled above. An unresolved positive divisor
  // cannot support a gain calculation for any other candidate.
  if (!isFiniteValue(pivot) || !(pivot > PIVOT_TOLERANCE && pivot > pivotError)) {
    return vec3f(getNaN());
  }
  let deviation = sqrt(pivot);
  let lowerDeviation = sqrt(pivot - pivotError);
  let upperDeviation = sqrt(pivot + pivotError);
  let rootScale = sqrt(params[paramsOffset]);
  var sum = vec2f(0.0);
  var lowerSum = vec2f(0.0);
  var upperSum = vec2f(0.0);
  // Restore units before squaring so a tiny normalized covariance can still produce a
  // representable gain. Retain contributions smaller than the running sum's spacing.
  for (var targetRow = CANDIDATE_COUNT; targetRow < DESIGN_POSITION_COUNT; targetRow++) {
    let entry = residualOffset + targetRow * CANDIDATE_COUNT + candidate;
    let conditionalCross = residual[entry];
    let crossError = residual[entry + RESIDUAL_LENGTH];
    let scaledCross = (conditionalCross / deviation) * rootScale;
    let lowerCross = (max(0.0, abs(conditionalCross) - crossError) / upperDeviation) * rootScale;
    let upperCross = ((abs(conditionalCross) + crossError) / lowerDeviation) * rootScale;
    sum = addCompensatedValue(sum, scaledCross * scaledCross);
    lowerSum = addCompensatedValue(lowerSum, lowerCross * lowerCross);
    upperSum = addCompensatedValue(upperSum, upperCross * upperCross);
  }
  let total = getCompensated(sum);
  if (!isFiniteValue(total)) { return vec3f(getNaN()); }
  return vec3f(total, getCompensated(lowerSum), getCompensated(upperSum));
}
`;

export const CHOOSE_DESIGN_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
struct Choice {
  row: u32,
  gain: f32,
  valid: bool
}
fn findChoice(checkRanking: bool) -> Choice {
  var result = Choice(MISSING_ROW, 0.0, true);
  for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
    let gain = scores[scoresOffset + candidate];
    if (!isFiniteValue(gain)) { return Choice(MISSING_ROW, 0.0, false); }
    if (gain > result.gain) { result = Choice(candidate, gain, true); }
  }
  // Only an actual pick needs a certified ranking. Reporting budget exhaustion just
  // needs to establish whether a computed gain remains.
  if (checkRanking && result.row != MISSING_ROW) {
    let winner = scoresOffset + result.row;
    let lowerGain = scores[winner + CANDIDATE_COUNT];
    let upperGain = scores[winner + 2u * CANDIDATE_COUNT];
    if (!(lowerGain > 0.0)) { return Choice(MISSING_ROW, 0.0, false); }
    for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
      let competitor = scoresOffset + candidate;
      let upper = scores[competitor + 2u * CANDIDATE_COUNT];
      let tied = scores[competitor] == result.gain &&
        scores[competitor + CANDIDATE_COUNT] == lowerGain && upper == upperGain;
      if (!tied && !(lowerGain > upper)) { return Choice(MISSING_ROW, 0.0, false); }
    }
  }
  return result;
}
`;

export const UPDATE_DESIGN_WGSL = /* wgsl */ `
let picked = state[stateOffset + PICKED_ROW];
let row = index / CANDIDATE_COUNT;
let column = index % CANDIDATE_COUNT;
if (row == picked || column == picked) { return; }
if (!hasMeasurementError() && row >= CANDIDATE_COUNT &&
    all(readDesignPosition(row) == readCandidate(picked))) {
  // A newly measured latent target is now known exactly.
  residual[residualOffset + index] = 0.0;
  residual[residualOffset + RESIDUAL_LENGTH + index] = 0.0;
  return;
}
// The picked row and column are read-only throughout this dispatch. Every other address is
// read and then written by exactly one invocation. Order candidate-candidate entries alike.
let first = min(row, column);
let second = max(row, column);
let leftEntry = residualOffset + second * CANDIDATE_COUNT + picked;
let rightEntry = residualOffset + picked * CANDIDATE_COUNT + first;
let errorEntry = residualOffset + RESIDUAL_LENGTH + index;
let left = residual[leftEntry];
let right = residual[rightEntry];
let pivot = bitcast<f32>(state[stateOffset + PICKED_PIVOT]);
let prior = residual[residualOffset + index];
let adjustment = left * (right / pivot);
residual[residualOffset + index] = prior - adjustment;

// Propagate the absolute errors through left * right / pivot. In particular,
// divide by the lower pivot bound so a small Schur denominator magnifies uncertainty.
let leftError = residual[leftEntry + RESIDUAL_LENGTH];
let rightError = residual[rightEntry + RESIDUAL_LENGTH];
let pivotError = residual[residualOffset + RESIDUAL_LENGTH + picked * CANDIDATE_COUNT + picked];
let ratioMagnitude = abs(right / pivot);
let ratioError = (rightError + ratioMagnitude * pivotError) / (pivot - pivotError);
let productError = (abs(left) + leftError) * ratioError + ratioMagnitude * leftError;
let roundingError = SCHUR_ROUNDING_ALLOWANCE * (abs(prior) + abs(adjustment));
residual[errorEntry] += productError + roundingError;
`;
