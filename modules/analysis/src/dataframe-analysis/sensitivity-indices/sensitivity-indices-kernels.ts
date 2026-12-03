// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {PERMUTATION_RANDOM_WGSL} from '../../analysis-core/kernels/permutation-random';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  SENSITIVITY_BOOTSTRAP_COUNTER_OFFSET,
  SENSITIVITY_RANDOM_PURPOSE,
  SENSITIVITY_SUMMARY_WORD_COUNT,
  SENSITIVITY_WORKGROUP_SIZE
} from './sensitivity-indices-parameters';

const SALIB_NORMALIZED_VARIANCE_CUTOFF = 2 ** -52;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export const SENSITIVITY_SUMMARY_WGSL = /* wgsl */ `
struct SensitivitySummary {
  count: f32,
  mean: f32,
  moment: f32,
  invalid: f32,
  firstSum: f32,
  totalSum: f32,
  secondMean: f32,
  secondMoment: f32,
}

fn invalidSummary() -> SensitivitySummary {
  var summary = SensitivitySummary();
  summary.invalid = 1.0;
  return summary;
}
`;

export function getSensitivitySummaryMergeWGSL(compensateSignedSum: boolean): string {
  return /* wgsl */ `
${compensateSignedSum ? ADDITION_ROUNDING_ERROR_WGSL : ''}

// Pairwise central moments avoid subtracting two large raw sums of squares.
fn mergeSummaries(left: SensitivitySummary, right: SensitivitySummary) -> SensitivitySummary {
  let count = left.count + right.count;
  let rightFraction = right.count / max(count, 1.0);
  let leftWeight = left.count * rightFraction;
  let difference = right.mean - left.mean;
  let secondDifference = right.secondMean - left.secondMean;
  // Empty tiles (or invalid leaves) contribute no central moment or mean.
  var mean = left.mean;
  var secondMean = left.secondMean;
  var correction = 0.0;
  var secondCorrection = 0.0;
  if (left.count == 0.0) {
    mean = right.mean;
    secondMean = right.secondMean;
  } else if (right.count > 0.0) {
    mean += difference * rightFraction;
    secondMean += secondDifference * rightFraction;
    correction = difference * (difference * leftWeight);
    ${compensateSignedSum ? '' : 'secondCorrection = secondDifference * (secondDifference * leftWeight);'}
  }
  let totalSum = left.totalSum + right.totalSum;
  ${
    compensateSignedSum
      ? 'secondCorrection = getAdditionRoundingError(left.totalSum, right.totalSum, totalSum);'
      : ''
  }
  return SensitivitySummary(
    count, mean, left.moment + right.moment + correction, max(left.invalid, right.invalid),
    left.firstSum + right.firstSum, totalSum,
    secondMean, left.secondMoment + right.secondMoment + secondCorrection
  );
}
`;
}

export const SENSITIVITY_SUMMARY_READ_WGSL = /* wgsl */ `
fn readSummary(summaryIndex: u32) -> SensitivitySummary {
  let offset = inputSummariesOffset + summaryIndex * ${SENSITIVITY_SUMMARY_WORD_COUNT}u;
  return SensitivitySummary(
    inputSummaries[offset], inputSummaries[offset + 1u],
    inputSummaries[offset + 2u], inputSummaries[offset + 3u],
    inputSummaries[offset + 4u], inputSummaries[offset + 5u],
    inputSummaries[offset + 6u], inputSummaries[offset + 7u]
  );
}
`;

export const SENSITIVITY_TREE_WGSL = /* wgsl */ `
var<workgroup> summaries: array<SensitivitySummary, ${SENSITIVITY_WORKGROUP_SIZE}>;

fn writeSummary(summaryIndex: u32, summary: SensitivitySummary) {
  let offset = outputSummariesOffset + summaryIndex * ${SENSITIVITY_SUMMARY_WORD_COUNT}u;
  outputSummaries[offset] = summary.count;
  outputSummaries[offset + 1u] = summary.mean;
  outputSummaries[offset + 2u] = summary.moment;
  outputSummaries[offset + 3u] = summary.invalid;
  outputSummaries[offset + 4u] = summary.firstSum;
  outputSummaries[offset + 5u] = summary.totalSum;
  outputSummaries[offset + 6u] = summary.secondMean;
  outputSummaries[offset + 7u] = summary.secondMoment;
}
`;

export const SENSITIVITY_TREE_BODY_WGSL = /* wgsl */ `
  if (workgroupIndex >= SERIES_COUNT * TILE_COUNT) { return; }
  let series = workgroupIndex / TILE_COUNT;
  let row = (workgroupIndex % TILE_COUNT) * ${SENSITIVITY_WORKGROUP_SIZE}u + localInvocationIndex;
  var summary = SensitivitySummary();
  if (row < ROW_COUNT) {
    summary = getContribution(series, row);
  }
  summaries[localInvocationIndex] = summary;
  workgroupBarrier();
  for (var stride = ${SENSITIVITY_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      summaries[localInvocationIndex] =
        mergeSummaries(summaries[localInvocationIndex], summaries[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    writeSummary(workgroupIndex, summaries[0]);
  }
`;

export const SENSITIVITY_CENTER_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn getContribution(column: u32, row: u32) -> SensitivitySummary {
  let anchor = modelOutputs[modelOutputsOffset + column];
  let value = modelOutputs[modelOutputsOffset + row * COLUMN_COUNT + column];
  if (!isFiniteValue(value) || !isFiniteValue(anchor)) { return invalidSummary(); }
  let difference = value - anchor;
  return SensitivitySummary(1.0, difference, 0.0, 0.0, difference / f32(ROW_COUNT), 0.0, 0.0, 0.0);
}
`;

export const SENSITIVITY_BOOTSTRAP_WGSL = /* wgsl */ `
${PERMUTATION_RANDOM_WGSL}
override BASE_SAMPLE_COUNT: u32;
`;

export const SENSITIVITY_BOOTSTRAP_BODY_WGSL = /* wgsl */ `
  let draw = index % BASE_SAMPLE_COUNT;
  let replicate = index / BASE_SAMPLE_COUNT;
  let seed = vec2u(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  var stream = createPhiloxStream(
    seed, draw, ${SENSITIVITY_BOOTSTRAP_COUNTER_OFFSET}u + replicate, ${SENSITIVITY_RANDOM_PURPOSE}u
  );
  draws[drawsOffset + index] = nextPhiloxBelow(&stream, BASE_SAMPLE_COUNT);
`;

export function getSobolContributionWGSL(bootstrap: boolean): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
override PARAMETER_COUNT: u32;
override RESULT_COUNT: u32;

fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let result = series % RESULT_COUNT;
  let parameter = result / COLUMN_COUNT;
  let column = result % COLUMN_COUNT;
  let centerOffset = centersOffset + column * ${SENSITIVITY_SUMMARY_WORD_COUNT}u;
  let center = centers[centerOffset + 4u];
  if (centers[centerOffset + 3u] != 0.0 || !isFiniteValue(center)) { return invalidSummary(); }
  var sampleRow = row;
  var originRow = 0u;
  ${
    bootstrap
      ? `
  let replicate = series / RESULT_COUNT;
  if (replicate != 0u) {
    let drawOffset = drawsOffset + (replicate - 1u) * ROW_COUNT;
    sampleRow = draws[drawOffset + row];
    originRow = draws[drawOffset];
  }
  `
      : ''
  }
  let stride = PARAMETER_COUNT + 2u;
  let base = modelOutputsOffset + sampleRow * stride * COLUMN_COUNT + column;
  let anchor = modelOutputs[modelOutputsOffset + column];
  let first = modelOutputs[base];
  let hybrid = modelOutputs[base + (parameter + 1u) * COLUMN_COUNT];
  let second = modelOutputs[base + (stride - 1u) * COLUMN_COUNT];
  // Keep the denominator independent of the hybrids' magnitude. Only the first-order
  // numerator uses the full-design center.
  let origin = modelOutputs[modelOutputsOffset + originRow * stride * COLUMN_COUNT + column];
  let centeredSecond = (second - anchor) - center;
  let pairDifference = second - first;
  let firstDifference = hybrid - first;
  // Record whether the pooled samples differ so a true zero can be distinguished from underflow.
  let hasVariation = f32(first != origin || second != origin);
  return SensitivitySummary(
    2.0, 0.5 * (first - origin) + 0.5 * (second - origin),
    (0.5 * pairDifference) * pairDifference, 0.0,
    centeredSecond * firstDifference, (0.5 * firstDifference) * firstDifference,
    0.0, hasVariation
  );
}
`;
}

export const SENSITIVITY_SOBOL_ESTIMATE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${SENSITIVITY_SUMMARY_WGSL}
${SENSITIVITY_SUMMARY_READ_WGSL}
`;

export const SENSITIVITY_SOBOL_ESTIMATE_BODY_WGSL = /* wgsl */ `
  let summary = readSummary(index);
  let column = index % COLUMN_COUNT;
  let centerOffset = centersOffset + column * ${SENSITIVITY_SUMMARY_WORD_COUNT}u;
  let fullVariance = centers[centerOffset + 2u] / centers[centerOffset];
  let pooledVariance = summary.moment / summary.count;
  let momentsUsable = summary.invalid == 0.0 && isFiniteValue(fullVariance) &&
    fullVariance >= ${MINIMUM_NORMAL_FLOAT32} && isFiniteValue(pooledVariance) &&
    (summary.secondMoment == 0.0 || pooledVariance >= ${MINIMUM_NORMAL_FLOAT32});
  var firstOrder = 0.0;
  var totalOrder = 0.0;
  // Normalizing every response divides the pooled variance by the full-column variance.
  if (momentsUsable && pooledVariance / fullVariance > ${SALIB_NORMALIZED_VARIANCE_CUTOFF}) {
    firstOrder = 2.0 * (summary.firstSum / summary.moment);
    totalOrder = 2.0 * (summary.totalSum / summary.moment);
  }
  let valid = momentsUsable &&
    isFiniteValue(firstOrder) && isFiniteValue(totalOrder);
  let offset = estimatesOffset + index * 4u;
  estimates[offset] = select(0.0, firstOrder, valid);
  estimates[offset + 1u] = select(0.0, totalOrder, valid);
  estimates[offset + 2u] = f32(valid);
  estimates[offset + 3u] = 0.0;
`;

export const SENSITIVITY_CONFIDENCE_WGSL = /* wgsl */ `
override RESULT_COUNT: u32;
fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let offset = estimatesOffset + ((row + 1u) * RESULT_COUNT + series) * 4u;
  if (estimates[offset + 2u] == 0.0) { return invalidSummary(); }
  return SensitivitySummary(1.0, estimates[offset], 0.0, 0.0, 0.0, 0.0, estimates[offset + 1u], 0.0);
}
`;

export const SENSITIVITY_MORRIS_STEP_CHECK_WGSL = /* wgsl */ `
override PARAMETER_COUNT: u32;
`;

export const SENSITIVITY_MORRIS_STEP_CHECK_BODY_WGSL = /* wgsl */ `
  // At most 64 parameters. Distinct positions in [1, PARAMETER_COUNT] form a permutation.
  var seenPositions = vec2u(0u);
  for (var parameter = 0u; parameter < PARAMETER_COUNT; parameter += 1u) {
    let step = steps[stepsOffset + index * PARAMETER_COUNT + parameter];
    if (step == 0 || step < -i32(PARAMETER_COUNT) || step > i32(PARAMETER_COUNT)) {
      trajectoryValidity[trajectoryValidityOffset + index] = 0u;
      return;
    }
    let position = u32(abs(step)) - 1u;
    let word = position / 32u;
    let bit = 1u << (position % 32u);
    if ((seenPositions[word] & bit) != 0u) {
      trajectoryValidity[trajectoryValidityOffset + index] = 0u;
      return;
    }
    seenPositions[word] |= bit;
  }
  trajectoryValidity[trajectoryValidityOffset + index] = 1u;
`;

export const SENSITIVITY_MORRIS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
override PARAMETER_COUNT: u32;
override COLUMN_COUNT: u32;
fn getEffect(parameter: u32, column: u32, row: u32, delta: f32) -> f32 {
  let step = steps[stepsOffset + row * PARAMETER_COUNT + parameter];
  let after = row * (PARAMETER_COUNT + 1u) + u32(abs(step));
  let afterOutput = modelOutputs[modelOutputsOffset + after * COLUMN_COUNT + column];
  let beforeOutput = modelOutputs[modelOutputsOffset + (after - 1u) * COLUMN_COUNT + column];
  if (!isFiniteValue(afterOutput) || !isFiniteValue(beforeOutput)) { return getNaN(); }
  return select(beforeOutput - afterOutput, afterOutput - beforeOutput, step > 0) / delta;
}

fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  let parameter = series / COLUMN_COUNT;
  let column = series % COLUMN_COUNT;
  let delta = parameters[parametersOffset];
  if (trajectoryValidity[trajectoryValidityOffset + row] == 0u ||
      trajectoryValidity[trajectoryValidityOffset] == 0u ||
      !isFiniteValue(delta) || delta <= 0.0 || delta > 1.0) { return invalidSummary(); }
  let effect = getEffect(parameter, column, row, delta);
  let origin = getEffect(parameter, column, 0u, delta);
  if (!isFiniteValue(effect) || !isFiniteValue(origin)) { return invalidSummary(); }
  // Center the moments on a fixed effect. Keep the raw signed effect in the compensated sum.
  return SensitivitySummary(
    1.0, effect - origin, 0.0, 0.0, select(0.0, origin, row == 0u), effect,
    abs(effect) - abs(origin), 0.0
  );
}
`;
