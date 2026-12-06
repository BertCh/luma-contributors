// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {METRIC_PAIR_WGSL} from './perception-metric-precision-wgsl';

export const NORMAL_ANGLE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}
${METRIC_PAIR_WGSL}

fn normalizedMetricNormal(value: vec3f) -> vec3f {
  if (!isFiniteValue(value.x) || !isFiniteValue(value.y) || !isFiniteValue(value.z)) {
    return vec3f(0.0);
  }
  let maximumComponent = max(abs(value.x), max(abs(value.y), abs(value.z)));
  if (maximumComponent == 0.0) { return vec3f(0.0); }
  let scaled = value / maximumComponent;
  return scaled / length(scaled);
}

// Near a strict cutoff, classify the original packed vectors using compensated dot
// and cross products. The rounded unit vectors can coincide on opposite sides
// of this boundary. A power-of-two rescale avoids overflow without rounding
// the significant components or changing the predicate.
fn scaledThresholdNormal(value: vec3f) -> vec3f {
  let largest = max(abs(value.x), max(abs(value.y), abs(value.z)));
  let exponent = 127 - i32(max(1u, bitcast<u32>(largest) >> 23u));
  // Scale by an exact binary exponent instead of relying on float division.
  return vec3f(ldexp(value.x, exponent), ldexp(value.y, exponent), ldexp(value.z, exponent));
}

fn normalBelowCutoff(firstValue: vec3f, secondValue: vec3f, cutoff: f32) -> bool {
  let predicted = scaledThresholdNormal(firstValue);
  let expected = scaledThresholdNormal(secondValue);
  let cosine = addMetricPairs(addMetricPairs(
    metricProduct(predicted.x, expected.x), metricProduct(predicted.y, expected.y)),
    metricProduct(predicted.z, expected.z));
  if (cosine.x <= 0.0) { return false; }
  let crossX = addMetricPairs(metricProduct(predicted.y, expected.z), -metricProduct(predicted.z, expected.y));
  let crossY = addMetricPairs(metricProduct(predicted.z, expected.x), -metricProduct(predicted.x, expected.z));
  let crossZ = addMetricPairs(metricProduct(predicted.x, expected.y), -metricProduct(predicted.y, expected.x));
  let sineSquared = addMetricPairs(addMetricPairs(
    squareMetricPair(crossX), squareMetricPair(crossY)), squareMetricPair(crossZ));
  let cosineSquared = squareMetricPair(cosine);
  if (cutoff == 30.0) {
    let tripleSine = addMetricPairs(metricProduct(3.0, sineSquared.x), vec2f(3.0 * sineSquared.y, 0.0));
    let difference = addMetricPairs(cosineSquared, -tripleSine);
    return difference.x > 0.0;
  }
  // Leading float32 and rounded residual of tan²(cutoff). The 22.5 degree
  // constant is 3 - 2√2, and 11.25 uses (1 - cos(22.5°))/(1 + cos(22.5°)).
  let tangentSquared = select(
    vec2f(0.03956612944602966, 4.5055037478647364e-10),
    vec2f(0.17157287895679474, -3.70298480767417e-09),
    cutoff == 22.5);
  let scaledCosine = addMetricPairs(metricProduct(cosineSquared.x, tangentSquared.x),
    vec2f(cosineSquared.x * tangentSquared.y + cosineSquared.y * tangentSquared.x, 0.0));
  let difference = addMetricPairs(scaledCosine, -sineSquared);
  return difference.x > 0.0;
}
`;

export const DEPTH_PRODUCT_SCALE_WGSL = /* wgsl */ `
const PRODUCT_EXPONENT_BIAS: i32 = 300;
fn depthExponent(value: f32) -> i32 {
  let word = bitcast<u32>(value);
  let exponent = word >> 23u;
  if (exponent != 0u) { return i32(exponent) - 127; }
  return i32(firstLeadingBit(word)) - 149;
}
fn depthSignificand(value: f32, exponent: i32) -> f32 {
  let word = bitcast<u32>(value);
  let shift = u32(max(0, -126 - exponent));
  return bitcast<f32>(((word << shift) & 0x007fffffu) | 0x3f800000u);
}
`;

export const DEPTH_MEDIAN_RATIO_WGSL = /* wgsl */ `
// The lower keys are ordinary nonnegative float32 words. Above the finite f32 range,
// keep incrementing the exponent field into the high bit instead of replacing the ratio
// by infinity. Ratios of positive f32 operands need at most exponent 277 from frexp,
// so their keys stay strictly below the missing-row sentinel.
fn depthMedianRatioKey(expected: f32, predicted: f32) -> u32 {
  let numerator = frexp(expected);
  let denominator = frexp(predicted);
  let ratio = frexp(numerator.fract / denominator.fract);
  let exponent = numerator.exp - denominator.exp + ratio.exp;
  if (exponent < -125) { return bitcast<u32>(ldexp(ratio.fract, exponent)); }
  return (u32(exponent + 126) << 23u) | (bitcast<u32>(ratio.fract) & 0x007fffffu);
}
`;

export const DEPTH_ERROR_BODY = /* wgsl */ `
  let predicted = predictionValues[predictionValuesOffset + index];
  let expected = referenceValues[referenceValuesOffset + index];
  let depthScale = alignmentScale[alignmentScaleOffset];
  var error = 0.0;
  if (predicted > 0.0) {
    let aligned = depthScale * predicted;
    if (!isFiniteValue(aligned) || !isFiniteValue(depthScale) || depthScale <= 0.0) {
      error = -1.0;
    } else {
      error = abs(aligned - expected);
    }
  }
  errorRows[errorRowsOffset + index] = error;
`;

export const DEPTH_METRIC_QUOTIENT_WGSL = /* wgsl */ `
// Inputs are finite, with a nonnegative numerator and a positive denominator.
fn divideDepthMetric(numerator: f32, denominator: f32) -> f32 {
  let denominatorWord = bitcast<u32>(denominator);
  if (denominatorWord < 0x7e800000u) { return numerator / denominator; }
  // At 2^126 and above, move both exponents down by three so the reciprocal
  // stays normal. Use integer exponent edits to keep fast math from canceling the scaling.
  let numeratorWord = bitcast<u32>(numerator);
  if (numeratorWord < 0x02000000u) {
    // Below 2^-123 the quotient is less than 2^-249, so it rounds to zero.
    return 0.0;
  }
  let exponentDecrement = 3u << 23u;
  return bitcast<f32>(numeratorWord - exponentDecrement) /
    bitcast<f32>(denominatorWord - exponentDecrement);
}
`;

export const DEPTH_METRICS_BODY = /* wgsl */ `
  let expected = referenceValues[referenceValuesOffset + index];
  let error = errorRows[errorRowsOffset + index];
  var relativeError = 0.0;
  var normalizedSquare = 0.0;
  var fault = 0u;
  if (expected > 0.0 && error >= 0.0) {
    let population = f32(includedTotal[includedTotalOffset]);
    // Dividing by the population before the reference is a fallback for a single
    // relative error larger than f32 when its contribution to the mean still fits.
    relativeError = divideDepthMetric(error, expected);
    if (isFiniteValue(relativeError)) {
      relativeError /= population;
    } else {
      relativeError = (error / population) / expected;
    }
    if (!isFiniteValue(relativeError)) {
      relativeError = 0.0;
      fault = 1u;
    }
    let maximumError = errorMaximum[errorMaximumOffset];
    if (maximumError > 0.0) {
      let normalized = divideDepthMetric(error, maximumError);
      normalizedSquare = normalized * normalized;
    }
  } else if (expected > 0.0) {
    fault = 1u;
  }
  relativeRows[relativeRowsOffset + index] = relativeError;
  squareRows[squareRowsOffset + index] = normalizedSquare;
  faultRows[faultRowsOffset + index] = fault;
`;
