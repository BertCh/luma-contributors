// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_WEIGHTED_SUM_WGSL} from './splat-weighted-sum-wgsl';

/** WGSL accumulator and publication rules for splat attribute raster blending. @internal */
export const SPLAT_ATTRIBUTE_SUM_WGSL = /* wgsl */ `
${SPLAT_WEIGHTED_SUM_WGSL}

fn addSplatAttributeValue(
  accumulator: ptr<function, SplatWeightedAccumulator>, value: f32, weight: f32, roundingMask: u32
) {
  if (!(*accumulator).extreme && abs(value) <= SPLAT_WEIGHTED_ORDINARY_MAXIMUM) {
    // Keep the legacy multiply-add expression for an ordinary component.
    addSplatCompensated(&(*accumulator).sum, value * weight);
    (*accumulator).minimum = min((*accumulator).minimum, value);
    (*accumulator).maximum = max((*accumulator).maximum, value);
  } else {
    *accumulator = addSplatExtremeWeightedValue(*accumulator, value, value * weight, roundingMask);
  }
}

fn getSplatAttributeResult(
  accumulator: SplatWeightedAccumulator, divisor: f32, normalize: bool, roundingMask: u32
) -> f32 {
  if (!accumulator.extreme) {
    let value = getSplatCompensated(accumulator.sum) / divisor;
    if (normalize) { return clamp(value, accumulator.minimum, accumulator.maximum); }
    return value;
  }
  let numerator = getSplatWeightedNumerator(accumulator, divisor, roundingMask);
  let result = numerator.x / divisor;
  if (normalize) {
    let mean = roundSplatWeightedQuotient(accumulator, numerator.x, divisor, result);
    if (numerator.y == 1.0) {
      return clamp(mean, accumulator.minimum, accumulator.maximum);
    }
    return restoreSplatWeightedMean(accumulator, mean, numerator.y);
  }
  // Mark an unrepresentable premultiplied sum so the raster can set its existing validity bit.
  if (numerator.y != 1.0 && abs(result) > 0x1.fffffep110f) {
    var nonfiniteWord = 0x7fc00000u;
    return bitcast<f32>(nonfiniteWord);
  }
  return result * numerator.y;
}
`;
