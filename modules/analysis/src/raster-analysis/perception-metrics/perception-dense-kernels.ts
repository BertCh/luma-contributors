// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const NORMAL_ANGLE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}

fn normalizedMetricNormal(value: vec3f) -> vec3f {
  if (!isFiniteValue(value.x) || !isFiniteValue(value.y) || !isFiniteValue(value.z)) {
    return vec3f(0.0);
  }
  let maximumComponent = max(abs(value.x), max(abs(value.y), abs(value.z)));
  if (maximumComponent == 0.0) { return vec3f(0.0); }
  let scaled = value / maximumComponent;
  return scaled / length(scaled);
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
    relativeError = error / expected;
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
      let normalized = error / maximumError;
      normalizedSquare = normalized * normalized;
    }
  } else if (expected > 0.0) {
    fault = 1u;
  }
  relativeRows[relativeRowsOffset + index] = relativeError;
  squareRows[squareRowsOffset + index] = normalizedSquare;
  faultRows[faultRowsOffset + index] = fault;
`;
