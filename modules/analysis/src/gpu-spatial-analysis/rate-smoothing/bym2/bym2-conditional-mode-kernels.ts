// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  BYM2_MAXIMUM_TOLERANCE,
  BYM2_MINIMUM_PRECISION,
  BYM2_MINIMUM_TOLERANCE,
  GPU_BYM2_MAXIMUM_COUNT
} from './bym2-parameters';

/** Bounds local backtracking work per Newton solve. */
const MAXIMUM_BACKTRACKS = 20;
/** Relative equilibrated Cholesky pivot below which float32 cannot reliably resolve the system. */
const MINIMUM_PIVOT_RATIO = 1e-7;

/** Storage layout shared by initialization, each gated solve and publication. @internal */
export function getBYM2StateLayout(rowCount: number, maximumIterations: number) {
  const coordinateCount = 2 * rowCount - 1;
  const fields = {
    ADJACENCY: rowCount ** 2,
    DEGREES: rowCount,
    OBSERVED: rowCount,
    EXPOSURE: rowCount,
    COORDINATES: coordinateCount,
    DIRECTION: coordinateCount,
    STRUCTURED: rowCount,
    UNSTRUCTURED: rowCount,
    MEANS: rowCount,
    STRUCTURED_SCALE: 1,
    UNSTRUCTURED_SCALE: 1,
    TOLERANCE: 1,
    DIRECTIONAL_DERIVATIVE: 1,
    VALIDITY: 1,
    ITERATION_COUNT: 1,
    CONVERGED: 1,
    INPUT_INCOMPLETE: 1
  };
  let stateLength = 0;
  // Emit the grounded row count as a literal because wgsl_reflect mistypes unsigned subtraction.
  let declarations = /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const GROUNDED_ROWS: u32 = ${rowCount - 1}u;
const COORDINATE_COUNT: u32 = ${coordinateCount}u;
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
`;
  for (const [field, length] of Object.entries(fields)) {
    declarations += `const ${field}: u32 = ${stateLength}u;\n`;
    stateLength += length;
  }
  return {
    stateLength,
    declarations: /* wgsl */ `${declarations}
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
fn getFitValue(index: u32) -> f32 {
  return fitState[fitStateOffset + index];
}
fn getConductance(row: u32, column: u32) -> f32 {
  return getFitValue(ADJACENCY + row * ROWS + column);
}
`
  };
}

// The unconstrained coordinates are z[0..n-2] and v[0..n-1]. The last z is zero.
// P z centers all n entries. The spatial contribution is a P z and the unstructured
// contribution is b v. The respective priors on z and v have precision Q_ground and I.
function getBYM2ObjectiveWGSL(): string {
  return /* wgsl */ `
fn setFitValue(index: u32, value: f32) {
  fitState[fitStateOffset + index] = value;
}
fn getCenteredCoefficient(row: u32, component: u32) -> f32 {
  return select(0.0, 1.0, row == component) - 1.0 / f32(ROWS);
}
fn getDesignEntry(row: u32, component: u32) -> f32 {
  if (component < GROUNDED_ROWS) {
    return getFitValue(STRUCTURED_SCALE) * getCenteredCoefficient(row, component);
  }
  return select(0.0, getFitValue(UNSTRUCTURED_SCALE), row == component - GROUNDED_ROWS);
}
fn getSpatialCoordinate(row: u32) -> f32 {
  if (row == GROUNDED_ROWS) { return 0.0; }
  return getFitValue(COORDINATES + row);
}
fn getMean(row: u32, logRisk: f32) -> f32 {
  let expected = getFitValue(EXPOSURE + row);
  if (expected == 0.0 || logRisk == 0.0) { return expected; }
  if (abs(logRisk) <= 80.0) { return expected * exp(logRisk); }
  return exp(log(expected) + logRisk);
}
fn getExponentialRemainder(change: f32) -> f32 {
  // Taylor form of exp(change) - 1 - change for abs(change) <= 0.125.
  return change * change * (0.5 + change * (1.0 / 6.0 + change *
    (1.0 / 24.0 + change * (1.0 / 120.0 + change * (1.0 / 720.0 + change / 5040.0)))));
}
fn getLikelihoodResidual(row: u32) -> f32 {
  let observed = getFitValue(OBSERVED + row);
  let logRisk = getFitValue(STRUCTURED + row) + getFitValue(UNSTRUCTURED + row);
  if (abs(logRisk) <= 0.125) {
    // The fitted mean rounds to the offset for tiny risks on the largest-count areas.
    // Evaluate the displacement before adding it to the baseline residual.
    let expected = getFitValue(EXPOSURE + row);
    return (expected - observed) + expected * (logRisk + getExponentialRemainder(logRisk));
  }
  return getFitValue(MEANS + row) - observed;
}
fn updateMoments() -> bool {
  var spatialMean = 0.0;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    spatialMean += getSpatialCoordinate(row) / f32(ROWS);
  }
  for (var row = 0u; row < ROWS; row++) {
    let structured = getFitValue(STRUCTURED_SCALE) * (getSpatialCoordinate(row) - spatialMean);
    let unstructured = getFitValue(UNSTRUCTURED_SCALE) *
      getFitValue(COORDINATES + GROUNDED_ROWS + row);
    let logRisk = structured + unstructured;
    let mean = getMean(row, logRisk);
    if (!isFiniteValue(logRisk) || !isFiniteValue(mean)) { return false; }
    setFitValue(STRUCTURED + row, structured);
    setFitValue(UNSTRUCTURED + row, unstructured);
    setFitValue(MEANS + row, mean);
  }
  return true;
}
`;
}

// Prepare the direction once at each reported iterate, including after the final budgeted step.
function getBYM2NewtonStepWGSL(coordinateCount: number, rowCount: number): string {
  return /* wgsl */ `
${getDenseCholeskyWGSL(coordinateCount)}
fn getPriorEntry(row: u32, column: u32) -> f32 {
  if (row >= GROUNDED_ROWS || getFitValue(STRUCTURED_SCALE) == 0.0) {
    return select(0.0, 1.0, row == column);
  }
  return select(-getConductance(row, column), getFitValue(DEGREES + row), row == column);
}
fn getSpatialDirection(
  direction: ptr<function, array<f32, ${coordinateCount}>>, row: u32
) -> f32 {
  if (row == GROUNDED_ROWS) { return 0.0; }
  return (*direction)[row];
}
fn getSpatialDirectionMean(direction: ptr<function, array<f32, ${coordinateCount}>>) -> f32 {
  var spatialMean = 0.0;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    spatialMean += (*direction)[row] / f32(ROWS);
  }
  return spatialMean;
}
fn getEffectDirection(
  direction: ptr<function, array<f32, ${coordinateCount}>>, row: u32, spatialMean: f32
) -> vec2<f32> {
  return vec2<f32>(
    getFitValue(STRUCTURED_SCALE) * (getSpatialDirection(direction, row) - spatialMean),
    getFitValue(UNSTRUCTURED_SCALE) * (*direction)[GROUNDED_ROWS + row]
  );
}
fn prepareNewtonStep() {
  var likelihoodResiduals: array<f32, ${rowCount}>;
  for (var row = 0u; row < ROWS; row++) {
    likelihoodResiduals[row] = getLikelihoodResidual(row);
  }
  var gradient: array<f32, ${coordinateCount}>;
  var direction: array<f32, ${coordinateCount}>;
  var stationary = true;
  for (var component = 0u; component < COORDINATE_COUNT; component++) {
    var gradientValue = getFitValue(COORDINATES + component);
    if (component < GROUNDED_ROWS && getFitValue(STRUCTURED_SCALE) != 0.0) {
      gradientValue = 0.0;
      let coordinate = getSpatialCoordinate(component);
      for (var neighbor = 0u; neighbor < ROWS; neighbor++) {
        gradientValue += getConductance(component, neighbor) *
          (coordinate - getSpatialCoordinate(neighbor));
      }
    }
    for (var row = 0u; row < ROWS; row++) {
      gradientValue += getDesignEntry(row, component) * likelihoodResiduals[row];
    }
    if (!isFiniteValue(gradientValue)) { setFitValue(VALIDITY, 0.0); return; }
    stationary = stationary && gradientValue == 0.0;
    gradient[component] = gradientValue;
    direction[component] = -gradientValue;
  }
  if (stationary) { setFitValue(CONVERGED, 1.0); return; }
  if (MAXIMUM_ITERATIONS == 0u) { return; }

  var hessian: array<f32, ${coordinateCount ** 2}>;
  for (var row = 0u; row < COORDINATE_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      var entry = getPriorEntry(row, column);
      for (var area = 0u; area < ROWS; area++) {
        entry += getFitValue(MEANS + area) * getDesignEntry(area, row) * getDesignEntry(area, column);
      }
      hessian[row * COORDINATE_COUNT + column] = entry;
    }
  }
  var factor = factorDenseCholesky_${coordinateCount}(
    &hessian, COORDINATE_COUNT, true, ${MINIMUM_PIVOT_RATIO});
  if (factor.status != 0u || !solveDenseCholesky_${coordinateCount}(&hessian, &factor, &direction)) {
    setFitValue(VALIDITY, 0.0);
    return;
  }
  // Check the full, undamped Newton displacement in each additive effect. A large mean in
  // one area cannot lower the threshold for a contrast in the other areas.
  let spatialMean = getSpatialDirectionMean(&direction);
  let tolerance = getFitValue(TOLERANCE);
  var converged = true;
  for (var row = 0u; row < ROWS; row++) {
    let change = getEffectDirection(&direction, row, spatialMean);
    if (!isFiniteValue(change.x) || !isFiniteValue(change.y)) {
      setFitValue(VALIDITY, 0.0);
      return;
    }
    let structuredLimit = tolerance * max(1.0, abs(getFitValue(STRUCTURED + row)));
    let independentLimit = tolerance * max(1.0, abs(getFitValue(UNSTRUCTURED + row)));
    converged = converged && abs(change.x) <= structuredLimit && abs(change.y) <= independentLimit;
  }
  if (converged) { setFitValue(CONVERGED, 1.0); return; }

  var derivative = 0.0;
  for (var component = 0u; component < COORDINATE_COUNT; component++) {
    derivative += gradient[component] * direction[component];
    setFitValue(DIRECTION + component, direction[component]);
  }
  if (!isFiniteValue(derivative) || derivative >= 0.0) {
    setFitValue(VALIDITY, 0.0);
    return;
  }
  setFitValue(DIRECTIONAL_DERIVATIVE, derivative);
}
`;
}

/** Validate the resident graph, compute the ICAR normalization and publish the starting state. @internal */
export function getBYM2InitializationWGSL(
  rowCount: number,
  slotCount: number,
  stateLength: number
) {
  const groundedRows = rowCount - 1;
  const coordinateCount = 2 * rowCount - 1;
  return {
    declarations: /* wgsl */ `
${getBYM2ObjectiveWGSL()}
${getDenseCholeskyWGSL(groundedRows)}
${getBYM2NewtonStepWGSL(coordinateCount, rowCount)}
`,
    body: /* wgsl */ `
for (var entry = 0u; entry < ${stateLength}u; entry++) { setFitValue(entry, 0.0); }
let incomplete = weightsLoss[weightsLossOffset];
setFitValue(INPUT_INCOMPLETE, select(0.0, 1.0, incomplete != 0u));
if (incomplete != 0u) { return; }

let mixing = parameters[parametersOffset];
let priorPrecision = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
if (!isFiniteValue(mixing) || mixing < 0.0 || mixing > 1.0 ||
    !isFiniteValue(priorPrecision) || priorPrecision < ${BYM2_MINIMUM_PRECISION} ||
    !isFiniteValue(tolerance) ||
    tolerance < ${BYM2_MINIMUM_TOLERANCE} || tolerance > ${BYM2_MAXIMUM_TOLERANCE}) {
  return;
}
setFitValue(TOLERANCE, tolerance);
if (rowOffsets[rowOffsetsOffset] != 0u) { return; }
var maximumWeight = 0.0;
for (var row = 0u; row < ROWS; row++) {
  let observed = counts[countsOffset + row];
  let expected = expectedCounts[expectedCountsOffset + row];
  if (observed > ${GPU_BYM2_MAXIMUM_COUNT}u || !isFiniteValue(expected) || expected < 0.0 ||
      (expected == 0.0 && observed != 0u)) { return; }
  setFitValue(OBSERVED + row, f32(observed));
  setFitValue(EXPOSURE + row, expected);

  let first = rowOffsets[rowOffsetsOffset + row];
  let end = rowOffsets[rowOffsetsOffset + row + 1u];
  if (first > end || end > ${slotCount}u || end - first >= ROWS) { return; }
  var previous = 0u;
  for (var slot = first; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    if (neighbor >= ROWS || neighbor == row || (slot != first && neighbor <= previous) ||
        !isFiniteValue(weight) || weight < 0.0) { return; }
    previous = neighbor;
    maximumWeight = max(maximumWeight, weight);
    setFitValue(ADJACENCY + row * ROWS + neighbor, weight);
  }
}
if (maximumWeight <= 0.0) { return; }
for (var row = 0u; row < ROWS; row++) {
  for (var column = 0u; column < row; column++) {
    if (getConductance(row, column) != getConductance(column, row)) { return; }
  }
}
var reached = 1u;
for (var sweep = 0u; sweep < ROWS; sweep++) {
  let before = reached;
  for (var row = 0u; row < ROWS; row++) {
    if ((reached & (1u << row)) == 0u) { continue; }
    for (var column = 0u; column < ROWS; column++) {
      if (getConductance(row, column) > 0.0) { reached |= 1u << column; }
    }
  }
  if (before == reached) { break; }
}
if (reached != (1u << ROWS) - 1u) { return; }

let precisionRoot = sqrt(priorPrecision);
let independentScale = sqrt(1.0 - mixing) / precisionRoot;
if (!isFiniteValue(independentScale)) { return; }
setFitValue(UNSTRUCTURED_SCALE, independentScale);

// At the independent endpoint the intact graph still needs validation, but the fit has
// no ICAR component. Leaving its scale zero also gives its unused coordinates identity precision.
if (mixing > 0.0) {
  // A common rescaling of all conductances cancels against the ICAR variance normalization.
  for (var row = 0u; row < ROWS; row++) {
    var degree = 0.0;
    for (var column = 0u; column < ROWS; column++) {
      let original = getConductance(row, column);
      let weight = original / maximumWeight;
      if (original > 0.0 && weight == 0.0) { return; }
      setFitValue(ADJACENCY + row * ROWS + column, weight);
      degree += weight;
    }
    setFitValue(DEGREES + row, degree);
  }

  var groundedPrecision: array<f32, ${groundedRows ** 2}>;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    for (var column = 0u; column <= row; column++) {
      groundedPrecision[row * GROUNDED_ROWS + column] =
        select(-getConductance(row, column), getFitValue(DEGREES + row), row == column);
    }
  }
  var factor = factorDenseCholesky_${groundedRows}(
    &groundedPrecision, GROUNDED_ROWS, true, ${MINIMUM_PIVOT_RATIO});
  if (factor.status != 0u) { return; }
  var logVarianceMean = 0.0;
  for (var row = 0u; row < ROWS; row++) {
    // For c = row of the centering map P, Var((P z)[row]) = c Q_ground^-1 c'.
    var solved: array<f32, ${groundedRows}>;
    for (var column = 0u; column < GROUNDED_ROWS; column++) {
      solved[column] = getCenteredCoefficient(row, column);
    }
    if (!solveDenseCholesky_${groundedRows}(&groundedPrecision, &factor, &solved)) { return; }
    var variance = 0.0;
    for (var column = 0u; column < GROUNDED_ROWS; column++) {
      variance += getCenteredCoefficient(row, column) * solved[column];
    }
    if (!isFiniteValue(variance) || variance <= 0.0) { return; }
    logVarianceMean += log(variance) / f32(ROWS);
  }
  let spatialScale = sqrt(mixing) / precisionRoot * exp(-0.5 * logVarianceMean);
  if (!isFiniteValue(spatialScale) || spatialScale <= 0.0) { return; }
  setFitValue(STRUCTURED_SCALE, spatialScale);
}
if (!updateMoments()) { return; }
setFitValue(VALIDITY, 1.0);
prepareNewtonStep();
`
  };
}

/** One damped Newton update using the current likelihood curvature. @internal */
export function getBYM2IterationWGSL(rowCount: number) {
  const coordinateCount = 2 * rowCount - 1;
  return {
    declarations: /* wgsl */ `
${getBYM2ObjectiveWGSL()}
${getBYM2NewtonStepWGSL(coordinateCount, rowCount)}
fn getPriorCurvature(direction: ptr<function, array<f32, ${coordinateCount}>>) -> f32 {
  var curvature = 0.0;
  let isSpatial = getFitValue(STRUCTURED_SCALE) != 0.0;
  for (var row = 0u; row < ROWS; row++) {
    let independent = (*direction)[GROUNDED_ROWS + row];
    curvature += independent * independent;
    if (!isSpatial) {
      let unusedDirection = getSpatialDirection(direction, row);
      curvature += unusedDirection * unusedDirection;
      continue;
    }
    for (var column = 0u; column < row; column++) {
      let difference = getSpatialDirection(direction, row) - getSpatialDirection(direction, column);
      let weightedDifference = sqrt(getConductance(row, column)) * difference;
      curvature += weightedDifference * weightedDifference;
    }
  }
  return curvature;
}
fn getPoissonCurvature(mean: f32, trialMean: f32, change: f32) -> f32 {
  if (abs(change) <= 0.125) {
    return mean * getExponentialRemainder(change);
  }
  return (trialMean - mean) - mean * change;
}
`,
    body: /* wgsl */ `
setFitValue(ITERATION_COUNT, getFitValue(ITERATION_COUNT) + 1.0);
var direction: array<f32, ${coordinateCount}>;
for (var component = 0u; component < COORDINATE_COUNT; component++) {
  direction[component] = getFitValue(DIRECTION + component);
}
let derivative = getFitValue(DIRECTIONAL_DERIVATIVE);
let spatialMean = getSpatialDirectionMean(&direction);
var logRiskDirection: array<f32, ${rowCount}>;
var largestChange = 0.0;
for (var row = 0u; row < ROWS; row++) {
  let effectDirection = getEffectDirection(&direction, row, spatialMean);
  let change = effectDirection.x + effectDirection.y;
  if (!isFiniteValue(change)) { setFitValue(VALIDITY, 0.0); return; }
  logRiskDirection[row] = change;
  largestChange = max(largestChange, abs(change));
}
// Start with at most four log-risk units per area, then use bounded Armijo backtracking.
// Compute the objective change as its linear term plus prior and Poisson curvature.
var step = 4.0 / max(4.0, largestChange);
let priorCurvature = getPriorCurvature(&direction);
var accepted = false;
for (var retry = 0u; retry < ${MAXIMUM_BACKTRACKS}u; retry++) {
  let linearChange = step * derivative;
  var objectiveChange = linearChange + 0.5 * step * step * priorCurvature;
  var finite = true;
  for (var row = 0u; row < ROWS; row++) {
    let change = step * logRiskDirection[row];
    let logRisk = getFitValue(STRUCTURED + row) + getFitValue(UNSTRUCTURED + row) + change;
    let trialMean = getMean(row, logRisk);
    finite = finite && isFiniteValue(logRisk) && isFiniteValue(trialMean);
    objectiveChange += getPoissonCurvature(getFitValue(MEANS + row), trialMean, change);
  }
  if (finite && isFiniteValue(objectiveChange) && objectiveChange <= 1e-4 * linearChange) {
    accepted = true;
    break;
  }
  step *= 0.5;
}
if (!accepted) { setFitValue(VALIDITY, 0.0); return; }
for (var component = 0u; component < COORDINATE_COUNT; component++) {
  setFitValue(COORDINATES + component, getFitValue(COORDINATES + component) + step * direction[component]);
}
if (!updateMoments()) { setFitValue(VALIDITY, 0.0); return; }
prepareNewtonStep();
`
  };
}
