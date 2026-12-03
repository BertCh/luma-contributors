// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_COVARIATE,
  SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN,
  SPATIAL_INTERACTION_GLM_MAXIMUM_DISPERSION,
  SPATIAL_INTERACTION_GLM_MAXIMUM_TOLERANCE,
  SPATIAL_INTERACTION_GLM_MINIMUM_DISPERSION,
  SPATIAL_INTERACTION_GLM_MINIMUM_TOLERANCE
} from './spatial-interaction-glm-parameters';
import type {GPUSpatialInteractionGLMProps} from './gpu-spatial-interaction-glm';

/** Flow sum, exposure sum, admitted count and malformed count. */
export const INITIAL_FIELD_COUNT = 4;
/** Maxima of negated and unnegated observed log offsets, in that order. */
export const OFFSET_EXTENT_FIELD_COUNT = 2;
/** Row scratch contains score, Fisher weight, curvature ratio, and numerical failure. */
export const ROW_STATISTIC_COUNT = 4;
/** Largest undamped log-mean change, curvature ratio and nonfinite-input flag. */
export const STEP_FIELD_COUNT = 3;

export function getInformationFieldCount(coefficientCount: number): number {
  return coefficientCount + (coefficientCount * (coefficientCount + 1)) / 2 + 1;
}

export function getFitStateLayout(coefficientCount: number) {
  const validity = 2 * coefficientCount;
  const invalidCount = validity + 4;
  return {
    directionStart: coefficientCount,
    validity,
    iterationCount: validity + 1,
    converged: validity + 2,
    validCount: validity + 3,
    invalidCount,
    length: invalidCount + 1
  };
}

export function getSpatialInteractionGLMKernelSources(
  props: Readonly<GPUSpatialInteractionGLMProps>
) {
  const coefficientCount = props.covariateCount + 1;
  // Emit the shared scratch layout as uint literals. The WGSL reflection parser can
  // misinfer the type of one module-scope constant initialized from another.
  const fitStateLayout = getFitStateLayout(coefficientCount);
  const invalidLogMeanField = getInformationFieldCount(coefficientCount) - 1;
  const negativeBinomial = props.family === 'negative-binomial';
  const shape = /* wgsl */ `
const COVARIATE_COUNT: u32 = ${props.covariateCount}u;
const COEFFICIENT_COUNT: u32 = ${coefficientCount}u;
const ROW_STATISTIC_COUNT: u32 = ${ROW_STATISTIC_COUNT}u;
const COEFFICIENTS_START: u32 = 0u;
const DIRECTION_START: u32 = ${fitStateLayout.directionStart}u;
const FIT_VALIDITY: u32 = ${fitStateLayout.validity}u;
const ITERATION_COUNT: u32 = ${fitStateLayout.iterationCount}u;
const CONVERGED: u32 = ${fitStateLayout.converged}u;
const VALID_COUNT: u32 = ${fitStateLayout.validCount}u;
const INVALID_COUNT: u32 = ${fitStateLayout.invalidCount}u;
// The equilibrated Schur pivot must be at least 1e-6 of its original diagonal.
const MINIMUM_PIVOT_RATIO: f32 = 1e-6;
// Keep exp(logMean) normal, and the largest exposure sum finite at the supported pair cap.
const MAXIMUM_ABSOLUTE_LOG_MEAN: f32 = ${getWGSLFloatLiteral(SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN)};
const MAXIMUM_ABSOLUTE_COVARIATE: f32 = ${getWGSLFloatLiteral(SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_COVARIATE)};
const MAXIMUM_FLOW: f32 = 16777216.0;
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
`;
  const pairState = /* wgsl */ `
fn getPairState(row: u32) -> u32 {
  return ${props.pairState ? 'pairStates[pairStatesOffset + row]' : '1u'};
}
`;
  const design = /* wgsl */ `
fn getLogOffset(row: u32) -> f32 {
  return ${props.offset ? 'offsets[offsetsOffset + row]' : '0.0'};
}
fn getDesignValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return covariates[covariatesOffset + row * COVARIATE_COUNT + column - 1u];
}
`;
  const linearPredictor = /* wgsl */ `
fn getLinearCombination(row: u32, start: u32) -> f32 {
  var result = 0.0;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    result = result + getDesignValue(row, column) * fitState[fitStateOffset + start + column];
  }
  return result;
}
`;
  const initialContribution = /* wgsl */ `
fn getInitialContribution(row: u32, field: u32) -> f32 {
  let rowState = getPairState(row);
  if (rowState == 2u) { return 0.0; }
  let flow = flows[flowsOffset + row];
  if (rowState == 0u) {
    return select(0.0, 1.0, field == 3u && (!isFiniteValue(flow) || flow != 0.0));
  }
  let logOffset = getLogOffset(row);
  var valid = rowState == 1u && isFiniteValue(flow) && flow >= 0.0 &&
    flow <= MAXIMUM_FLOW && floor(flow) == flow &&
    isFiniteValue(logOffset) && abs(logOffset) <= MAXIMUM_ABSOLUTE_LOG_MEAN;
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    let value = getDesignValue(row, column);
    valid = valid && isFiniteValue(value) && abs(value) <= MAXIMUM_ABSOLUTE_COVARIATE;
  }
  if (!valid) { return select(0.0, 1.0, field == 3u); }
  switch field {
    case 0u: { return flow; }
    case 1u: { return exp(logOffset); }
    case 2u: { return 1.0; }
    default: { return 0.0; }
  }
}
`;
  const offsetExtentContribution = /* wgsl */ `
fn getOffsetExtentContribution(row: u32, field: u32) -> f32 {
  if (getPairState(row) != 1u) { return -MAXIMUM_ABSOLUTE_LOG_MEAN; }
  let logOffset = getLogOffset(row);
  if (!isFiniteValue(logOffset) || abs(logOffset) > MAXIMUM_ABSOLUTE_LOG_MEAN) {
    return -MAXIMUM_ABSOLUTE_LOG_MEAN;
  }
  return select(-logOffset, logOffset, field == 1u);
}
`;

  const minimumTolerance = getWGSLFloatLiteral(
    Math.fround(SPATIAL_INTERACTION_GLM_MINIMUM_TOLERANCE)
  );
  const maximumTolerance = getWGSLFloatLiteral(SPATIAL_INTERACTION_GLM_MAXIMUM_TOLERANCE);
  const minimumDispersion = getWGSLFloatLiteral(
    Math.fround(SPATIAL_INTERACTION_GLM_MINIMUM_DISPERSION)
  );
  const maximumDispersion = getWGSLFloatLiteral(SPATIAL_INTERACTION_GLM_MAXIMUM_DISPERSION);
  const initialize = /* wgsl */ `
  let tolerance = parameters[parametersOffset];
  let dispersion = parameters[parametersOffset + 1u];
  let flowSum = totals[totalsOffset];
  let exposureSum = totals[totalsOffset + 1u];
  let validCount = totals[totalsOffset + 2u];
  let invalidCount = totals[totalsOffset + 3u];
  let valid = invalidCount == 0.0 && validCount >= f32(COEFFICIENT_COUNT) &&
    flowSum > 0.0 && isFiniteValue(flowSum) && exposureSum > 0.0 &&
    isFiniteValue(exposureSum) && isFiniteValue(tolerance) &&
    tolerance >= ${minimumTolerance} && tolerance <= ${maximumTolerance} &&
    ${negativeBinomial ? `isFiniteValue(dispersion) && dispersion >= ${minimumDispersion} && dispersion <= ${maximumDispersion}` : 'dispersion == 0.0'};
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    fitState[fitStateOffset + COEFFICIENTS_START + column] = 0.0;
    fitState[fitStateOffset + DIRECTION_START + column] = 0.0;
  }
  if (valid) {
    var intercept = log(flowSum) - log(exposureSum);
    ${
      props.offset
        ? `
    let minimumOffset = -offsetExtrema[offsetExtremaOffset];
    let maximumOffset = offsetExtrema[offsetExtremaOffset + 1u];
    intercept = clamp(
      intercept,
      -MAXIMUM_ABSOLUTE_LOG_MEAN - minimumOffset,
      MAXIMUM_ABSOLUTE_LOG_MEAN - maximumOffset);
    // Zero is feasible even if rounding the limiting intercept put a trial just outside.
    if (intercept + minimumOffset < -MAXIMUM_ABSOLUTE_LOG_MEAN ||
        intercept + maximumOffset > MAXIMUM_ABSOLUTE_LOG_MEAN) { intercept = 0.0; }
    `
        : ''
    }
    fitState[fitStateOffset + COEFFICIENTS_START] = intercept;
  }
  fitState[fitStateOffset + FIT_VALIDITY] = select(0.0, 1.0, valid);
  fitState[fitStateOffset + ITERATION_COUNT] = 0.0;
  fitState[fitStateOffset + CONVERGED] = 0.0;
  fitState[fitStateOffset + VALID_COUNT] = validCount;
  fitState[fitStateOffset + INVALID_COUNT] = invalidCount;
`;

  // In eta = log(mu), the score is (y-mu)/(1+dispersion*mu). Fisher's expected
  // curvature is mu/(1+dispersion*mu); the observed curvature adds the ratio below.
  const mapRows = /* wgsl */ `
  let start = rowStatisticsOffset + index * ROW_STATISTIC_COUNT;
  rowStatistics[start] = 0.0;
  rowStatistics[start + 1u] = 0.0;
  rowStatistics[start + 2u] = 0.0;
  rowStatistics[start + 3u] = 0.0;
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 || getPairState(index) != 1u) { return; }
  let logMean = getLogOffset(index) + getLinearCombination(index, COEFFICIENTS_START);
  if (!isFiniteValue(logMean) || abs(logMean) > MAXIMUM_ABSOLUTE_LOG_MEAN) {
    rowStatistics[start + 3u] = 1.0;
    return;
  }
  let mean = exp(logMean);
  let flow = flows[flowsOffset + index];
  ${
    negativeBinomial
      ? `
  let dispersion = parameters[parametersOffset + 1u];
  let denominator = 1.0 + dispersion * mean;
  rowStatistics[start] = (flow - mean) / denominator;
  rowStatistics[start + 1u] = mean / denominator;
  rowStatistics[start + 2u] = (1.0 + dispersion * flow) / denominator;`
      : `
  rowStatistics[start] = flow - mean;
  rowStatistics[start + 1u] = mean;
  rowStatistics[start + 2u] = 1.0;`
  }
`;
  const informationContribution = /* wgsl */ `
fn getInformationContribution(row: u32, field: u32) -> f32 {
  let start = rowStatisticsOffset + row * ROW_STATISTIC_COUNT;
  if (field == ${invalidLogMeanField}u) {
    return rowStatistics[start + 3u];
  }
  // Excluded rows may carry nonfinite covariates, so avoid even a zero-weight product.
  let weight = rowStatistics[start + 1u];
  if (weight <= 0.0) { return 0.0; }
  if (field < COEFFICIENT_COUNT) {
    return rowStatistics[start] * getDesignValue(row, field);
  }
  var entry = field - COEFFICIENT_COUNT;
  for (var lowerRow = 0u; lowerRow < COEFFICIENT_COUNT; lowerRow++) {
    let rowWidth = lowerRow + 1u;
    if (entry < rowWidth) {
      let scale = sqrt(weight);
      return (scale * getDesignValue(row, lowerRow)) * (scale * getDesignValue(row, entry));
    }
    entry = entry - rowWidth;
  }
  return 0.0;
}
`;
  const stepContribution = /* wgsl */ `
fn getStepContribution(row: u32, field: u32) -> f32 {
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0) { return 0.0; }
  let start = rowStatisticsOffset + row * ROW_STATISTIC_COUNT;
  if (rowStatistics[start + 1u] <= 0.0) { return 0.0; }
  let curvatureRatio = rowStatistics[start + 2u];
  if (field == 1u) { return select(0.0, curvatureRatio, isFiniteValue(curvatureRatio)); }
  let change = getLinearCombination(row, DIRECTION_START);
  let finiteChange = isFiniteValue(change);
  if (field == 2u) { return select(1.0, 0.0, finiteChange && isFiniteValue(curvatureRatio)); }
  if (!finiteChange) { return 0.0; }
  return abs(change);
}
`;

  const factorInformation = /* wgsl */ `
${getDenseCholeskyWGSL(coefficientCount)}
fn loadInformation() -> array<f32, ${coefficientCount ** 2}> {
  var matrix: array<f32, ${coefficientCount ** 2}>;
  var field = COEFFICIENT_COUNT;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      matrix[row * COEFFICIENT_COUNT + column] = totals[totalsOffset + field];
      field = field + 1u;
    }
  }
  return matrix;
}
fn hasInvalidLogMean() -> bool {
  return totals[totalsOffset + ${invalidLogMeanField}u] != 0.0;
}
`;

  const solve = /* wgsl */ `
  fitState[fitStateOffset + ITERATION_COUNT] += 1.0;
  if (hasInvalidLogMean()) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  var matrix = loadInformation();
  var factorization = factorDenseCholesky_${coefficientCount}(&matrix, COEFFICIENT_COUNT, true, MINIMUM_PIVOT_RATIO);
  if (factorization.status != 0u) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  var direction: array<f32, ${coefficientCount}>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    direction[column] = totals[totalsOffset + column];
    if (!isFiniteValue(direction[column])) {
      fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
      return;
    }
  }
  if (!solveDenseCholesky_${coefficientCount}(&matrix, &factorization, &direction)) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    fitState[fitStateOffset + DIRECTION_START + column] = direction[column];
  }
`;

  // Bound |delta eta| along the trial by 0.5 and t * observed/Fisher curvature by 1.
  // The observed curvature at shifted eta is at most exp(0.5) times its current value
  // for both families. Thus a Fisher direction with this step is an ascent in exact arithmetic.
  const advance = /* wgsl */ `
  let logMeanChange = totals[totalsOffset];
  let curvatureRatio = totals[totalsOffset + 1u];
  if (totals[totalsOffset + 2u] != 0.0) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
  }
  if (fitState[fitStateOffset + FIT_VALIDITY] != 0.0) {
    if (logMeanChange <= parameters[parametersOffset]) {
      fitState[fitStateOffset + CONVERGED] = 1.0;
    } else {
      let step = min(1.0 / max(1.0, curvatureRatio), 0.5 / max(0.5, logMeanChange));
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let value = fitState[fitStateOffset + COEFFICIENTS_START + column] +
          step * fitState[fitStateOffset + DIRECTION_START + column];
        if (!isFiniteValue(value)) { fitState[fitStateOffset + FIT_VALIDITY] = 0.0; }
        fitState[fitStateOffset + COEFFICIENTS_START + column] = value;
      }
    }
  }
`;

  const finalize = /* wgsl */ `
  var valid = fitState[fitStateOffset + FIT_VALIDITY] != 0.0 && !hasInvalidLogMean();
  let converged = fitState[fitStateOffset + CONVERGED] != 0.0;
  var uncertainty: array<f32, ${coefficientCount}>;
  if (valid) {
    var matrix = loadInformation();
    var factorization = factorDenseCholesky_${coefficientCount}(&matrix, COEFFICIENT_COUNT, true, MINIMUM_PIVOT_RATIO);
    valid = factorization.status == 0u;
    if (valid && converged) {
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let variance = getDenseCholeskyInverseDiagonal_${coefficientCount}(&matrix, &factorization, column);
        valid = valid && isFiniteValue(variance) && variance > 0.0;
        uncertainty[column] = sqrt(variance);
      }
    }
  }
  fitState[fitStateOffset + FIT_VALIDITY] = select(0.0, 1.0, valid);
  fitState[fitStateOffset + CONVERGED] = select(0.0, 1.0, valid && converged);
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    coefficients[coefficientsOffset + column] = select(
      getNaN(), fitState[fitStateOffset + COEFFICIENTS_START + column], valid);
    standardErrors[standardErrorsOffset + column] = select(
      getNaN(), uncertainty[column], valid && converged);
  }
`;

  const predict = /* wgsl */ `
  var prediction = getNaN();
  let rowState = getPairState(index);
  if (rowState == 0u && flows[flowsOffset + index] == 0.0) {
    prediction = 0.0;
  } else if (rowState == 1u && fitState[fitStateOffset + FIT_VALIDITY] != 0.0) {
    prediction = exp(getLogOffset(index) + getLinearCombination(index, COEFFICIENTS_START));
  }
  predictions[predictionsOffset + index] = prediction;
`;

  const publishStatus = /* wgsl */ `
  let valid = fitState[fitStateOffset + FIT_VALIDITY] != 0.0;
  let converged = fitState[fitStateOffset + CONVERGED] != 0.0;
  validity[validityOffset] = select(0u, 1u, valid);
  validCount[validCountOffset] = u32(fitState[fitStateOffset + VALID_COUNT]);
  invalidCount[invalidCountOffset] = u32(fitState[fitStateOffset + INVALID_COUNT]);
  iterationCount[iterationCountOffset] = u32(fitState[fitStateOffset + ITERATION_COUNT]);
  convergedFlag[convergedFlagOffset] = select(0u, 1u, valid && converged);
  iterationLimitReached[iterationLimitReachedOffset] = select(
    0u, 1u, valid && !converged);
`;

  return {
    shape,
    pairState,
    design,
    linearPredictor,
    initialContribution,
    offsetExtentContribution,
    initialize,
    mapRows,
    informationContribution,
    stepContribution,
    factorInformation,
    solve,
    advance,
    finalize,
    predict,
    publishStatus
  };
}
