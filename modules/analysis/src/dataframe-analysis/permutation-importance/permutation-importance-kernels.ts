// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  FIXED_POINT_WGSL,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT,
  type GPUPermutationImportanceMetric
} from './permutation-importance-parameters';

// Consecutive class indices fit exactly in float32 up to this exclusive bound.
const CLASS_INDEX_LIMIT = 16_777_216;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
export const REGRESSION_CHANGE_REDUCTION_NODE_COUNT = 5;
export const PERMUTATION_SCORE_WORKGROUP_SIZE = 256;

export function getPermutationChangeTermCount(metric: GPUPermutationImportanceMetric): number {
  // Baseline and trial each supply a loss and residual correction. MSE adds both square errors.
  return {accuracy: 1, mae: 4, mse: 6}[metric];
}

export function getPermutationScoreScale(metric: GPUPermutationImportanceMetric, rowCount: number) {
  if (metric === 'accuracy') {
    // Sum exact 0/1 contributions before dividing by the row count.
    return {restoreFactor: Math.fround(1 / rowCount), scoreLimit: rowCount};
  }
  const rowExponent = Math.ceil(Math.log2(rowCount));
  // Scale both operands before subtracting, and scale the residual before squaring it.
  const residualScale = 2 ** -(metric === 'mse' ? rowExponent + 1 : 2 * rowExponent + 1);
  const lossScale = metric === 'mse' ? residualScale ** 2 : residualScale;
  const restoreFactor = Math.fround(1 / (rowCount * lossScale));
  // Each accepted row contributes at most maxFloat32 / restoreFactor. Because restoreFactor
  // is at least twice rowCount, even a sum of all accepted row magnitudes cannot overflow.
  let scoreLimit = Math.fround(MAXIMUM_FLOAT32 / restoreFactor);
  if (!Number.isFinite(Math.fround(scoreLimit * restoreFactor))) {
    scoreLimit = Math.fround(scoreLimit * (1 - 2 ** -24));
  }
  return {residualScale, restoreFactor, scoreLimit};
}

export function getPermutationScoreWGSL(
  metric: GPUPermutationImportanceMetric,
  paired: boolean
): {declarations: string; body: string} {
  const regression = metric !== 'accuracy';
  const corrected = paired && regression;
  const termsPerRow = getPermutationChangeTermCount(metric);
  const declarations = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${corrected ? ADDITION_ROUNDING_ERROR_WGSL : ''}
${corrected && metric === 'mse' ? MULTIPLICATION_ROUNDING_ERROR_WGSL : ''}
override SCORE_LIMIT: f32;
${regression ? 'override RESIDUAL_SCALE: f32;' : ''}
`;
  const checkClasses =
    metric === 'accuracy'
      ? /* wgsl */ `
  usable = usable && predicted >= 0.0 && observed >= 0.0 &&
    predicted < ${CLASS_INDEX_LIMIT}.0 && observed < ${CLASS_INDEX_LIMIT}.0 &&
    floor(predicted) == predicted && floor(observed) == observed;`
      : '';
  const getLoss = {
    accuracy: 'loss = select(1.0, 0.0, predicted == observed);',
    mae: 'loss = abs(residual);',
    // No finite float32 square exists at or above 2^64. The loss sentinel handles those rows.
    mse: 'if (abs(residual) < 18446744073709551616.0) { loss = residual * residual; }'
  }[metric];
  const correction =
    metric === 'mse'
      ? /* wgsl */ `terms[2] = residualError * (2.0 * residual + residualError);
    terms[3] = -previousError * (2.0 * previousResidual + previousError);
    terms[4] = getMultiplicationRoundingError(residual, residual, loss);
    terms[5] = -getMultiplicationRoundingError(previousResidual, previousResidual, baselineLoss);`
      : /* wgsl */ `terms[2] = select(-residualError, residualError, residual >= 0.0);
    terms[3] = select(previousError, -previousError, previousResidual >= 0.0);`;
  const pairedChanges = corrected
    ? /* wgsl */ `var terms: array<f32, ${termsPerRow}>;
  let before = baselinePredictions[baselinePredictionsOffset + index];
  if (usable && predicted != before) {
    let previous = before * RESIDUAL_SCALE;
    let previousResidual = previous - scaledObserved;
    let residualError = getAdditionRoundingError(scaledPrediction, -scaledObserved, residual);
    let previousError = getAdditionRoundingError(previous, -scaledObserved, previousResidual);
    // Keep the two losses and their corrections separate until the signed integer reduction.
    terms[0] = loss;
    terms[1] = -baselineLoss;
    ${correction}
  }
  let changeBase = changesOffset + index * ${termsPerRow}u;
  for (var term = 0u; term < ${termsPerRow}u; term++) {
    changes[changeBase + term] = terms[term];
  }`
    : 'changes[changesOffset + index] = select(0.0, loss - baselineLoss, usable);';
  const body = /* wgsl */ `let predicted = predictions[predictionsOffset + index];
  let observed = targets[targetsOffset + index];
  var usable = isFiniteValue(predicted) && isFiniteValue(observed);${checkClasses}
  ${regression ? 'let scaledPrediction = predicted * RESIDUAL_SCALE;\n  let scaledObserved = observed * RESIDUAL_SCALE;\n  var residual = 0.0;' : ''}
  var loss = -1.0;
  if (usable) {
    ${regression ? 'residual = scaledPrediction - scaledObserved;' : ''}
    ${getLoss}
  }
  usable = loss >= 0.0 && loss <= SCORE_LIMIT;
  ${
    paired
      ? /* wgsl */ `let baselineLoss = baselineLosses[baselineLossesOffset + index];
  usable = usable && baselineLoss >= 0.0;
  ${pairedChanges}`
      : 'baselineLosses[baselineLossesOffset + index] = select(-1.0, loss, usable);'
  }
  losses[lossesOffset + index] = select(0.0, loss, usable);
  ${
    metric === 'mse'
      ? /* wgsl */ `// Flag a potentially flushed square so an all-zero reduction cannot certify it.
  let couldUnderflow = predicted != observed && loss < 0x1p-126f;
  rowStatuses[rowStatusesOffset + index] = select(2u, select(0u, 1u, couldUnderflow), usable);`
      : 'rowStatuses[rowStatusesOffset + index] = select(2u, 0u, usable);'
  }`;
  return {declarations, body};
}

export const FINITE_SCORE_WGSL = /* wgsl */ `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}`;

export const ACCUMULATE_PERMUTATION_CHANGES_WGSL = {
  declarations: /* wgsl */ `${FIXED_POINT_WGSL}
${getFixedPointAtomicAddWGSL('sumWords')}
override HEADROOM_BITS: u32;
override CHANGE_TERM_COUNT: u32;
var<workgroup> partialChanges: array<vec3<u32>, ${PERMUTATION_SCORE_WORKGROUP_SIZE}>;`,
  body: /* wgsl */ `let unitExponent = getFixedPointUnitExponent(scale[scaleOffset], HEADROOM_BITS);
  var subtotal = vec3<u32>(0u);
  if (index < INVOCATION_COUNT) {
    let start = changesOffset + index * CHANGE_TERM_COUNT;
    for (var term = 0u; term < ${getPermutationChangeTermCount('mse')}u; term++) {
      if (term == CHANGE_TERM_COUNT) { break; }
      subtotal = addFixedPoint(subtotal, quantizeFixedPoint(changes[start + term], unitExponent));
    }
  }
  partialChanges[localInvocationIndex] = subtotal;
  workgroupBarrier();
  for (var stride = ${PERMUTATION_SCORE_WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      partialChanges[localInvocationIndex] = addFixedPoint(
        partialChanges[localInvocationIndex], partialChanges[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    addFixedPointToSumWords(0u, partialChanges[0]);
  }`
};

export const SUMMARIZE_PERMUTATION_SCORES_WGSL = /* wgsl */ `
  let baseline = trialChanges[trialChangesOffset];
  if (index == 0u) { baselineScore[baselineScoreOffset] = baseline; }
  let featureBase = trialChangesOffset + 1u + index * REPEAT_COUNT;
  var usable = isFiniteValue(baseline);
  var minimumChange = 3.402823466e+38;
  var maximumChange = -3.402823466e+38;
  for (var repeatIndex = 0u; repeatIndex < ${GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT}u; repeatIndex++) {
    if (repeatIndex == REPEAT_COUNT) { break; }
    let change = trialChanges[featureBase + repeatIndex];
    if (!isFiniteValue(change)) {
      usable = false;
      break;
    }
    minimumChange = min(minimumChange, change);
    maximumChange = max(maximumChange, change);
  }
  var meanIncrease = getNaN();
  var deviation = getNaN();
  if (usable) {
    meanIncrease = minimumChange;
    deviation = 0.0;
    let changeRange = maximumChange - minimumChange;
    if (changeRange > 0.0) {
      // Compute the variance on [0, 1] before restoring the score scale.
      var normalizedMean = 0.0;
      var squaredDeviations = 0.0;
      for (var repeatIndex = 0u; repeatIndex < ${GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT}u; repeatIndex++) {
        if (repeatIndex == REPEAT_COUNT) { break; }
        let normalized = (trialChanges[featureBase + repeatIndex] - minimumChange) / changeRange;
        let delta = normalized - normalizedMean;
        normalizedMean += delta / f32(repeatIndex + 1u);
        squaredDeviations += delta * (normalized - normalizedMean);
      }
      meanIncrease += changeRange * normalizedMean;
      deviation = changeRange * sqrt(max(0.0, squaredDeviations / f32(REPEAT_COUNT)));
    }
    usable = abs(meanIncrease) <= SCORE_LIMIT && deviation <= SCORE_LIMIT;
    if (usable) {
      meanIncrease *= SCORE_RESTORE;
      deviation *= SCORE_RESTORE;
    }
  }
  // Publish one representation of zero for unchanged predictions.
  let canonicalMean = select(meanIncrease, 0.0, meanIncrease == 0.0);
  mean[meanOffset + index] = select(getNaN(), canonicalMean, usable);
  standardDeviation[standardDeviationOffset + index] = select(getNaN(), deviation, usable);
  validity[validityOffset + index] = select(0u, 1u, usable);`;
