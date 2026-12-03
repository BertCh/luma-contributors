// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../kernels/scaled-planar-distance-wgsl';

/** [maximum logit, local normalizer, invalid-row flag], followed by normalized value channels. */
export const ATTENTION_SUMMARY_WORDS = 3;

/** Carry the relative weight's exponent until after it multiplies the value. */
export const ATTENTION_VALUE_RANGE_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
fn relativeWeight(score: f32, maximum: f32) -> PlanarDistanceValue {
  if (score < 0.0 && maximum > 0.0 && (score <= -0x1p127f || maximum >= 0x1p127f)) {
    return PlanarDistanceValue(0.0, 0);
  }
  let difference = score - maximum;
  if (difference >= -70.0) { return getPlanarDistanceValue(exp(difference), 0); }
  // Even the largest float32 value times a uint32 mass cannot contribute here.
  if (difference <= -256.0) { return PlanarDistanceValue(0.0, 0); }
  let exponent = floor(difference * 1.4426950408889634);
  let significand = exp(fma(-exponent, 0.6931471805599453, difference));
  return getPlanarDistanceValue(significand, i32(exponent));
}

fn attentionWeightMass(weight: PlanarDistanceValue) -> f32 {
  return ldexp(weight.significand, weight.exponent);
}

fn normalizeAttentionValue(weighted: PlanarDistanceValue, mass: f32, magnitude: f32) -> f32 {
  let value = getPlanarDistanceValue(weighted.significand / mass, weighted.exponent);
  if (value.significand == 0.0 || value.exponent < -149) { return 0.0; }
  // Roundoff in the weights and sums can put the average above its largest input.
  // Clamp before converting to float32, where such an overshoot could overflow.
  let bound = frexp(magnitude);
  if (value.exponent > bound.exp ||
      (value.exponent == bound.exp && abs(value.significand) > bound.fract)) {
    return sign(value.significand) * magnitude;
  }
  let firstExponent = min(value.exponent, PLANAR_MAXIMUM_CONVERSION_EXPONENT);
  return ldexp(ldexp(value.significand, firstExponent), value.exponent - firstExponent);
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
  var leftRelative = PlanarDistanceValue(0.0, 0);
  var rightRelative = PlanarDistanceValue(0.0, 0);
  if (leftMass > 0.0) { leftRelative = relativeWeight(summaries[left], maximum); }
  if (rightMass > 0.0) { rightRelative = relativeWeight(summaries[right], maximum); }
  let leftWeight = leftMass * attentionWeightMass(leftRelative);
  let rightWeight = rightMass * attentionWeightMass(rightRelative);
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
    if (leftRelative.significand > 0.0) {
      leftValue = summaries[left + ${ATTENTION_SUMMARY_WORDS}u + channel];
      if (leftWeight == 0.0 && !isFiniteValue(leftValue)) { leftValue = 0.0; }
    }
    if (rightRelative.significand > 0.0) {
      rightValue = summaries[right + ${ATTENTION_SUMMARY_WORDS}u + channel];
      if (rightWeight == 0.0 && !isFiniteValue(rightValue)) { rightValue = 0.0; }
    }
    if (isFiniteValue(leftValue) && isFiniteValue(rightValue)) {
      let magnitude = max(abs(leftValue), abs(rightValue));
      let leftContribution = multiplyPlanarDistanceValues(
        leftRelative, getPlanarDistanceValue(leftValue, 0));
      let rightContribution = multiplyPlanarDistanceValues(
        rightRelative, getPlanarDistanceValue(rightValue, 0));
      let weighted = addPlanarDistanceValues(
        multiplyPlanarDistanceValues(leftContribution, getPlanarDistanceValue(leftMass, 0)),
        multiplyPlanarDistanceValues(rightContribution, getPlanarDistanceValue(rightMass, 0)));
      result = normalizeAttentionValue(weighted, mass, magnitude);
    } else {
      result = getNaN();
    }
  }
  destination[destinationOffset + index] = result;
`
  };
}
