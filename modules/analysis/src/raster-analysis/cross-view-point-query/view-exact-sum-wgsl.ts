// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FRAME_DYADIC_WGSL} from '../../splat-analysis/operations/splat-frame-dyadic-wgsl';

/** Exact sum of up to 1024 products of finite float32 inputs, rounded only on extraction. */
export const VIEW_EXACT_SUM_WGSL = /* wgsl */ `
${SPLAT_FRAME_DYADIC_WGSL}

// The least product bit is 2^-298. The largest absolute sum is below
// 1024 * (2^128)^2 = 2^266, so 18 u32 words leave room for the sign.
alias ViewExactSum = array<u32, 18>;

fn addViewExactProduct(sum: ptr<function, ViewExactSum>, first: f32, second: f32) {
  let left = getFrameFloatParts(first);
  let right = getFrameFloatParts(second);
  if (left.mantissa == 0u || right.mantissa == 0u) { return; }
  let product = multiplyUint32Wide(left.mantissa, right.mantissa);
  let bitOffset = u32(left.exponent + right.exponent + 298);
  let lowestWord = bitOffset / 32u;
  let shift = bitOffset % 32u;
  let shifted = shiftLeftUint64(product, shift);
  let upper = shiftRightUint64(product, 32u - shift).x;
  let parts = vec3u(shifted.y, shifted.x, upper);
  let negative = left.negative != right.negative;
  var carry = 0u;
  for (var word = lowestWord; word < 18u; word++) {
    let previous = (*sum)[word];
    let offset = word - lowestWord;
    var part = 0u;
    if (offset < 3u) { part = parts[offset]; }
    if (negative) {
      let difference = previous - part;
      (*sum)[word] = difference - carry;
      carry = u32(previous < part || difference < carry);
    } else {
      let added = previous + part;
      (*sum)[word] = added + carry;
      carry = u32(added < previous || (*sum)[word] < added);
    }
    if (offset >= 2u && carry == 0u) { break; }
  }
}

fn getViewExactSum(input: ViewExactSum) -> FrameDyadic {
  let negative = input[17] >> 31u;
  var carry = negative;
  var highest = -1;
  var window = vec4u(0u);
  var discarded = 0u;
  var significant = vec4u(0u);
  for (var word = 0u; word < 18u; word++) {
    var value = input[word];
    if (negative != 0u) {
      let inverted = ~value;
      value = inverted + carry;
      carry = u32(value < inverted);
    }
    discarded |= window.w;
    window = vec4u(value, window.xyz);
    if (value != 0u) {
      highest = i32(word);
      significant = vec4u(window.xyz, window.w | u32(discarded != 0u));
    }
  }
  if (highest < 0) { return FRAME_DYADIC_ZERO; }
  // Carry a sticky bit through the final alignment for round-to-even ties.
  let rightShift = u32(max(0, i32(firstLeadingBit(significant.x)) - 24));
  if ((significant.w & ((1u << rightShift) - 1u)) != 0u) {
    significant.w |= 1u << rightShift;
  }
  return normalizeFrameWords(significant, -298 + (highest - 3) * 32, negative);
}
`;
