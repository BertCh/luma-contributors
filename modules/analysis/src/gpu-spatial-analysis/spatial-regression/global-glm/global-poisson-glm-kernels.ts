// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPoissonGLMDesignWGSL,
  getPoissonGLMInformationTermsWGSL,
  getPoissonGLMLinearCombinationWGSL,
  getPoissonGLMLogOffsetWGSL,
  POISSON_GLM_INITIAL_TERMS_WGSL
} from '../../../analysis-core/kernels/poisson-glm-wgsl';
import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGlobalPoissonGLMProps} from './gpu-global-poisson-glm';
import {
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN,
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_OFFSET,
  GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_PREDICTOR,
  GLOBAL_POISSON_GLM_MAXIMUM_RESPONSE,
  GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE,
  GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE,
  GLOBAL_POISSON_GLM_STATUS,
  GPU_GLOBAL_POISSON_GLM_MINIMUM_INFORMATION_DIAGONAL,
  GPU_GLOBAL_POISSON_GLM_MINIMUM_PIVOT_RATIO
} from './global-poisson-glm-parameters';

export const INITIAL_FIELD_COUNT = 4;
export const STEP_FIELD_COUNT = 2;
export const GLOBAL_POISSON_GLM_ROW_WORDS = 3;
export const GLOBAL_POISSON_GLM_HEADER_WORDS = 5;

export function getGlobalPoissonGLMInformationFieldCount(coefficientCount: number): number {
  return 1 + coefficientCount + (coefficientCount * (coefficientCount + 1)) / 2;
}

export function getGlobalPoissonGLMKernelSources(props: GPUGlobalPoissonGLMProps) {
  const coefficientCount = props.predictorCount + 1;
  const minimumTolerance = getWGSLFloatLiteral(Math.fround(GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE));
  const maximumTolerance = getWGSLFloatLiteral(Math.fround(GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE));
  const shape = /* wgsl */ `
const COEFFICIENT_COUNT = ${coefficientCount}u;
const ROW_WORDS = ${GLOBAL_POISSON_GLM_ROW_WORDS}u;
const ROW_ELIGIBILITY = 0u;
const ROW_MEAN = 1u;
const ROW_RESIDUAL = 2u;

const CODE = 0u;
const VALID_COUNT = 1u;
const INVALID_COUNT = 2u;
const ITERATION_COUNT = 3u;
const CONVERGED = 4u;
const COEFFICIENT_START = ${GLOBAL_POISSON_GLM_HEADER_WORDS}u;
const DIRECTION_START = COEFFICIENT_START + COEFFICIENT_COUNT;

const OK = ${GLOBAL_POISSON_GLM_STATUS.OK}.0;
const NO_USABLE_ROWS = ${GLOBAL_POISSON_GLM_STATUS.NO_USABLE_ROWS}.0;
const ZERO_RESPONSE = ${GLOBAL_POISSON_GLM_STATUS.ZERO_RESPONSE}.0;
const RANK_DEFICIENT = ${GLOBAL_POISSON_GLM_STATUS.RANK_DEFICIENT}.0;
const NUMERICAL_FAILURE = ${GLOBAL_POISSON_GLM_STATUS.NUMERICAL_FAILURE}.0;
const INVALID_PARAMETERS = ${GLOBAL_POISSON_GLM_STATUS.INVALID_PARAMETERS}.0;
const INFORMATION_UNDERFLOW = ${GLOBAL_POISSON_GLM_STATUS.INFORMATION_UNDERFLOW}.0;

const EXCLUDED_ROW = 0.0;
const USABLE_ROW = 1.0;
const INVALID_ROW = 2.0;
const MAXIMUM_LOG_MEAN = ${getWGSLFloatLiteral(GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN)};
`;
  const design = getPoissonGLMDesignWGSL(
    props.predictors
      ? `predictors[predictorsOffset + row * ${props.predictorCount}u + column - 1u]`
      : undefined
  );
  const logOffset = getPoissonGLMLogOffsetWGSL(
    props.offset ? 'logOffsets[logOffsetsOffset + row]' : '0.0'
  );
  const linearCombination = getPoissonGLMLinearCombinationWGSL('state');
  const classify = /* wgsl */ `
  let rowBase = rowsOffset + index * ROW_WORDS;
  ${
    props.mask
      ? `if (rowMask[rowMaskOffset + index] == 0u) {
    rows[rowBase + ROW_ELIGIBILITY] = EXCLUDED_ROW;
    return;
  }`
      : ''
  }
  let observed = response[responseOffset + index];
  let offsetValue = getLogOffset(index);
  var valid = isFiniteValue(observed) && observed >= 0.0 &&
    observed <= ${getWGSLFloatLiteral(GLOBAL_POISSON_GLM_MAXIMUM_RESPONSE)} &&
    floor(observed) == observed && isFiniteValue(offsetValue) &&
    abs(offsetValue) <= ${getWGSLFloatLiteral(GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_OFFSET)};
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    let value = getDesignValue(index, column);
    valid = valid && isFiniteValue(value) &&
      abs(value) <= ${getWGSLFloatLiteral(GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_PREDICTOR)};
  }
  rows[rowBase + ROW_ELIGIBILITY] = select(INVALID_ROW, USABLE_ROW, valid);
`;
  const initialContribution = /* wgsl */ `
${POISSON_GLM_INITIAL_TERMS_WGSL}
fn getInitialContribution(row: u32, field: u32) -> f32 {
  let eligibility = rows[rowsOffset + row * ROW_WORDS + ROW_ELIGIBILITY];
  if (field == 3u) { return select(0.0, 1.0, eligibility == INVALID_ROW); }
  if (eligibility != USABLE_ROW) { return 0.0; }
  if (field >= ${INITIAL_FIELD_COUNT}u) {
    let predictorBits = bitcast<u32>(getDesignValue(row, field - ${INITIAL_FIELD_COUNT - 1}u));
    return select(0.0, 1.0, (predictorBits & 0x7fffffffu) != 0u);
  }
  return getPoissonInitialTerm(field, response[responseOffset + row], getLogOffset(row));
}
`;
  const initialize = /* wgsl */ `
  let tolerance = parameters[parametersOffset];
  let responseSum = initialTotals[initialTotalsOffset];
  let exposureSum = initialTotals[initialTotalsOffset + 1u];
  let validCount = initialTotals[initialTotalsOffset + 2u];
  var statusCode = OK;
  var intercept = 0.0;
  if (!isFiniteValue(tolerance) || tolerance < ${minimumTolerance} || tolerance > ${maximumTolerance}) {
    statusCode = INVALID_PARAMETERS;
  } else if (validCount == 0.0) {
    statusCode = NO_USABLE_ROWS;
  } else if (validCount < f32(COEFFICIENT_COUNT)) {
    statusCode = RANK_DEFICIENT;
  } else if (responseSum == 0.0) {
    statusCode = ZERO_RESPONSE;
  } else {
    intercept = log(responseSum) - log(exposureSum);
  }
  state[stateOffset + CODE] = statusCode;
  state[stateOffset + VALID_COUNT] = validCount;
  state[stateOffset + INVALID_COUNT] = initialTotals[initialTotalsOffset + 3u];
  state[stateOffset + ITERATION_COUNT] = 0.0;
  state[stateOffset + CONVERGED] = 0.0;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    state[stateOffset + COEFFICIENT_START + column] = select(0.0, intercept, column == 0u);
    state[stateOffset + DIRECTION_START + column] = 0.0;
  }
`;
  const mapRows = /* wgsl */ `
  let rowBase = rowsOffset + index * ROW_WORDS;
  if (state[stateOffset + CODE] != OK || rows[rowBase + ROW_ELIGIBILITY] != USABLE_ROW) { return; }
  let linear = getLinearCombination(index, COEFFICIENT_START) + getLogOffset(index);
  if (!isFiniteValue(linear) || abs(linear) > MAXIMUM_LOG_MEAN) {
    rows[rowBase + ROW_MEAN] = -1.0;
    rows[rowBase + ROW_RESIDUAL] = 0.0;
    return;
  }
  let mean = exp(linear);
  rows[rowBase + ROW_MEAN] = mean;
  rows[rowBase + ROW_RESIDUAL] = response[responseOffset + index] - mean;
`;
  // The log link gives score Xᵀ(y - mean) and Fisher matrix Xᵀ diag(mean) X.
  // Solving for the coefficient increment avoids forming IRLS working responses.
  const informationContribution = /* wgsl */ `
${getPoissonGLMInformationTermsWGSL(false)}
fn getInformationContribution(row: u32, field: u32) -> f32 {
  if (state[stateOffset + CODE] != OK) { return 0.0; }
  let rowBase = rowsOffset + row * ROW_WORDS;
  if (rows[rowBase + ROW_ELIGIBILITY] != USABLE_ROW) { return 0.0; }
  let mean = rows[rowBase + ROW_MEAN];
  if (field == 0u) { return select(0.0, 1.0, mean < 0.0); }
  if (mean < 0.0) { return 0.0; }
  return getPoissonInformationTerm(row, field - 1u, rows[rowBase + ROW_RESIDUAL], mean);
}
`;
  const factor = /* wgsl */ `
  if (state[stateOffset + CODE] != OK) { return; }
  if (totals[totalsOffset] != 0.0) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
    return;
  }
  var matrix: array<f32, ${coefficientCount ** 2}>;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    let triangleStart = row * (row + 1u) / 2u;
    for (var column = 0u; column <= row; column++) {
      matrix[row * COEFFICIENT_COUNT + column] =
        totals[totalsOffset + 1u + COEFFICIENT_COUNT + triangleStart + column];
    }
    // A nonzero design column with a zero or subnormal weighted sum of squares has
    // lost binary32 range before factorization. A truly zero column stays a rank failure.
    if (row > 0u &&
        matrix[row * COEFFICIENT_COUNT + row] <
          ${getWGSLFloatLiteral(GPU_GLOBAL_POISSON_GLM_MINIMUM_INFORMATION_DIAGONAL)} &&
        initialTotals[initialTotalsOffset + ${INITIAL_FIELD_COUNT - 1}u + row] > 0.0) {
      state[stateOffset + CODE] = INFORMATION_UNDERFLOW;
      return;
    }
  }
  var factorization = factorDenseCholesky_${coefficientCount}(
    &matrix, COEFFICIENT_COUNT, true, ${getWGSLFloatLiteral(GPU_GLOBAL_POISSON_GLM_MINIMUM_PIVOT_RATIO)}
  );
  if (factorization.status != 0u) {
    state[stateOffset + CODE] = select(RANK_DEFICIENT, NUMERICAL_FAILURE, factorization.status == 1u);
    return;
  }
`;
  const solve = /* wgsl */ `
${factor}
  var direction: array<f32, ${coefficientCount}>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    direction[column] = totals[totalsOffset + 1u + column];
  }
  if (!solveDenseCholesky_${coefficientCount}(&matrix, &factorization, &direction)) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
    return;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    state[stateOffset + DIRECTION_START + column] = direction[column];
  }
`;
  const stepContribution = /* wgsl */ `
fn getStepContribution(row: u32, field: u32) -> f32 {
  if (state[stateOffset + CODE] != OK ||
      rows[rowsOffset + row * ROW_WORDS + ROW_ELIGIBILITY] != USABLE_ROW) { return 0.0; }
  let change = getLinearCombination(row, DIRECTION_START);
  let finite = isFiniteValue(change);
  if (field == 1u) { return select(1.0, 0.0, finite); }
  if (!finite) { return 0.0; }
  return abs(change);
}
`;
  // For |X delta| <= 1 after scaling, exp(change) - 1 - change <= (e - 2) * change².
  // Combined with scoreᵀ delta = deltaᵀ information delta this bounds the loss of a Newton step.
  const advance = /* wgsl */ `
  let maximumChange = totals[totalsOffset];
  if (totals[totalsOffset + 1u] != 0.0) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
  } else {
    let step = 1.0 / max(1.0, maximumChange);
    var finite = true;
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      let updated = state[stateOffset + COEFFICIENT_START + column] +
        step * state[stateOffset + DIRECTION_START + column];
      state[stateOffset + COEFFICIENT_START + column] = updated;
      finite = finite && isFiniteValue(updated);
    }
    if (finite) {
      state[stateOffset + ITERATION_COUNT] += 1.0;
      state[stateOffset + CONVERGED] = select(0.0, 1.0, maximumChange <= parameters[parametersOffset]);
    } else {
      state[stateOffset + CODE] = NUMERICAL_FAILURE;
    }
  }
`;
  const publishCoefficients = /* wgsl */ `
  coefficients[coefficientsOffset + index] = select(
    getNaN(), state[stateOffset + COEFFICIENT_START + index], state[stateOffset + CODE] == OK
  );
`;
  const publishMeans = /* wgsl */ `
  let rowBase = rowsOffset + index * ROW_WORDS;
  var mean = getNaN();
  if (state[stateOffset + CODE] == OK && rows[rowBase + ROW_ELIGIBILITY] == USABLE_ROW) {
    mean = rows[rowBase + ROW_MEAN];
  }
  fittedMeans[fittedMeansOffset + index] = mean;
`;
  const publishStatus = /* wgsl */ `
  let statusCode = state[stateOffset + CODE];
  let usable = statusCode == OK;
  let didConverge = usable && state[stateOffset + CONVERGED] == 1.0;
  validity[validityOffset] = u32(usable);
  validCount[validCountOffset] = u32(state[stateOffset + VALID_COUNT]);
  invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
  iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
  converged[convergedOffset] = u32(didConverge);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !didConverge);
  code[codeOffset] = u32(statusCode);
`;
  return {
    shape,
    design,
    logOffset,
    linearCombination,
    classify,
    initialContribution,
    initialize,
    mapRows,
    informationContribution,
    factor,
    solve,
    stepContribution,
    advance,
    publishCoefficients,
    publishMeans,
    publishStatus,
    finite: IS_FINITE_VALUE_WGSL,
    nan: GET_NAN_WGSL,
    cholesky: IS_FINITE_VALUE_WGSL + getDenseCholeskyWGSL(coefficientCount)
  };
}
