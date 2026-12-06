// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Split geometric arithmetic through integer words so relaxed float math cannot erase the residual. */
export const METRIC_PAIR_WGSL = /* wgsl */ `
${FIXED_POINT_WGSL}
${UINT64_WGSL}

fn splitMetricFixedPoint(words: vec3<u32>, unitExponent: i32) -> vec2f {
  let leading = getFixedPointFloat(words, unitExponent);
  // Subtract the leading float in the original integer units before rounding
  // the residual. A floating-point subtraction could be reassociated away.
  let remainder = addFixedPoint(words, negateFixedPoint(quantizeFixedPoint(leading, unitExponent)));
  return vec2f(leading, getFixedPointFloat(remainder, unitExponent));
}

fn metricProduct(first: f32, second: f32) -> vec2f {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  let firstExponent = (firstWord >> 23u) & 255u;
  let secondExponent = (secondWord >> 23u) & 255u;
  let firstSignificand = (firstWord & 0x7fffffu) | select(0u, 0x800000u, firstExponent != 0u);
  let secondSignificand = (secondWord & 0x7fffffu) | select(0u, 0x800000u, secondExponent != 0u);
  let product = multiplyUint32Wide(firstSignificand, secondSignificand);
  let magnitude = vec3<u32>(product.y, product.x, 0u);
  let negative = ((firstWord ^ secondWord) >> 31u) != 0u;
  let unitExponent = i32(max(firstExponent, 1u)) + i32(max(secondExponent, 1u)) - 300;
  return splitMetricFixedPoint(select(magnitude, negateFixedPoint(magnitude), negative), unitExponent);
}

fn addMetricPairs(first: vec2f, second: vec2f) -> vec2f {
  let exponent = max(
    max(getFixedPointExponentBits(first.x), getFixedPointExponentBits(first.y)),
    max(getFixedPointExponentBits(second.x), getFixedPointExponentBits(second.y)));
  // Reserve headroom for four input terms. Around unit scale the accumulator
  // keeps over 90 fractional bits, including both float32 expansion terms.
  let unitExponent = getFixedPointUnitExponent(exponent, 3u);
  let firstWords = addFixedPoint(quantizeFixedPoint(first.x, unitExponent), quantizeFixedPoint(first.y, unitExponent));
  let secondWords = addFixedPoint(quantizeFixedPoint(second.x, unitExponent), quantizeFixedPoint(second.y, unitExponent));
  return splitMetricFixedPoint(addFixedPoint(firstWords, secondWords), unitExponent);
}

fn squareMetricPair(value: vec2f) -> vec2f {
  let squared = metricProduct(value.x, value.x);
  return addMetricPairs(squared, vec2f((2.0 * value.x) * value.y, value.y * value.y));
}
`;
