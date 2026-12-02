// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NEURAL_POWER_OF_TWO_SCALE_WGSL} from './neural-kernel';

/** [maximum logit, local normalizer, invalid-row flag], followed by normalized value channels. */
export const ATTENTION_SUMMARY_WORDS = 3;

/** Shared by the tile and merge passes. Leave exponent headroom for up to uint32 key counts. */
export const ATTENTION_VALUE_RANGE_WGSL = /* wgsl */ `
${NEURAL_POWER_OF_TWO_SCALE_WGSL}
fn relativeWeight(score: f32, maximum: f32) -> f32 {
  if (score < 0.0 && maximum > 0.0 && (score < -0x1p127f || maximum > 0x1p127f)) {
    return 0.0;
  }
  return exp(score - maximum);
}
fn valueScaleExponent(magnitude: f32) -> i32 {
  if (magnitude == 0.0) { return 0; }
  return max(0, frexp(magnitude).exp - 90);
}
fn restoreAttentionValue(scaled: f32, magnitude: f32, exponent: i32) -> f32 {
  let bound = shrinkNeuralValue(magnitude, exponent);
  return ldexp(clamp(scaled, -bound, bound), exponent);
}
`;

export function getNeuralAttentionMergeShader(
  queryRows: number,
  valueWidth: number,
  inputCount: number,
  final: boolean
) {
  const outputCount = Math.ceil(inputCount / 2);
  const summaryWidth = valueWidth + ATTENTION_SUMMARY_WORDS;
  const wordsPerOutput = final ? valueWidth : summaryWidth;
  const channelOffset = final ? 'word' : `word - ${ATTENTION_SUMMARY_WORDS}u`;
  return {
    invocationCount: queryRows * outputCount * wordsPerOutput,
    declarations: ATTENTION_VALUE_RANGE_WGSL,
    body: `
  let word = index % ${wordsPerOutput}u;
  let summary = index / ${wordsPerOutput}u;
  let leftTile = (summary % ${outputCount}u) * 2u;
  let left = summariesOffset + ((summary / ${outputCount}u) * ${inputCount}u + leftTile) * ${summaryWidth}u;
  let rightExists = leftTile + 1u < ${inputCount}u;
  let right = left + ${summaryWidth}u;
  let leftMass = summaries[left + 1u];
  var rightMass = 0.0;
  var maximum = summaries[left];
  var failed = summaries[left + 2u] != 0.0;
  if (rightExists) {
    rightMass = summaries[right + 1u];
    if (rightMass > 0.0 && (leftMass == 0.0 || summaries[right] > maximum)) {
      maximum = summaries[right];
    }
    failed = failed || summaries[right + 2u] != 0.0;
  }
  var leftWeight = 0.0;
  var rightWeight = 0.0;
  if (leftMass > 0.0) { leftWeight = leftMass * relativeWeight(summaries[left], maximum); }
  if (rightMass > 0.0) { rightWeight = rightMass * relativeWeight(summaries[right], maximum); }
  let mass = leftWeight + rightWeight;
  ${
    final
      ? ''
      : `if (word < ${ATTENTION_SUMMARY_WORDS}u) {
    if (word == 0u) { destination[destinationOffset + index] = maximum; }
    if (word == 1u) { destination[destinationOffset + index] = mass; }
    if (word == 2u) { destination[destinationOffset + index] = select(0.0, 1.0, failed); }
    return;
  }`
  }
  let channel = ${channelOffset};
  var result = 0.0;
  if (failed) {
    result = getNaN();
  } else if (mass > 0.0) {
    var leftValue = 0.0;
    var rightValue = 0.0;
    if (leftWeight > 0.0) { leftValue = summaries[left + ${ATTENTION_SUMMARY_WORDS}u + channel]; }
    if (rightWeight > 0.0) { rightValue = summaries[right + ${ATTENTION_SUMMARY_WORDS}u + channel]; }
    if (isFiniteValue(leftValue) && isFiniteValue(rightValue)) {
      let magnitude = max(abs(leftValue), abs(rightValue));
      let exponent = valueScaleExponent(magnitude);
      let weighted =
        shrinkNeuralValue(leftValue, exponent) * leftWeight +
        shrinkNeuralValue(rightValue, exponent) * rightWeight;
      result = restoreAttentionValue(weighted / mass, magnitude, exponent);
    } else {
      result = getNaN();
    }
  }
  destination[destinationOffset + index] = result;
`
  };
}
