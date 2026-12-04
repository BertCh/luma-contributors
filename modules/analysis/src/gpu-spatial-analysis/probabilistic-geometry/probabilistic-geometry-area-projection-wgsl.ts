// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

// The doubled projection has at most 4 * 256 terms of magnitude <= 2^120.
// The doubled shoelace sum has just two products per vertex at the same scale.
// The shared product helper uses units of 2^-298. The signed sum needs at most
// 430 bits, including the sign, so 14 words cover all partials and merges.
const AREA_SIGNED_SUM_WORD_COUNT = 14;

export const AREA_SIGNED_SUM_WGSL = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(AREA_SIGNED_SUM_WORD_COUNT)}

const AREA_SIGNED_SUM_WORD_COUNT: u32 = ${AREA_SIGNED_SUM_WORD_COUNT}u;
alias AreaSignedSum = array<u32, ${AREA_SIGNED_SUM_WORD_COUNT}>;

fn addAreaEdge(sum: ptr<function, AreaSignedSum>, current: vec2f, following: vec2f) {
  let currentBits = bitcast<vec2u>(current);
  let followingBits = bitcast<vec2u>(following);
  for (var axis = 0u; axis < 2u; axis++) {
    addExactFloat32Product(sum, currentBits[axis], followingBits[1u - axis], 1u, axis == 1u);
  }
}

fn addAreaProjectionVertex(
  sum: ptr<function, AreaSignedSum>,
  previous: vec2f,
  following: vec2f,
  loading: vec2f
) {
  let previousBits = bitcast<vec2u>(previous);
  let followingBits = bitcast<vec2u>(following);
  let loadingBits = bitcast<vec2u>(loading);
  // Expand the gradient before multiplying. Each term enters the same exact
  // signed sum, including cancellation within an axis difference or across vertices.
  let coordinates = vec4u(followingBits.y, previousBits.y, previousBits.x, followingBits.x);
  let loadings = loadingBits.xxyy;
  for (var term = 0u; term < 4u; term++) {
    addExactFloat32Product(sum, coordinates[term], loadings[term], 1u, (term & 1u) != 0u);
  }
}

fn mergeAreaSignedSum(sum: ptr<function, AreaSignedSum>, partial: AreaSignedSum) {
  var partialWords = partial;
  var carry = 0u;
  for (var word = 0u; word < AREA_SIGNED_SUM_WORD_COUNT; word++) {
    let previous = (*sum)[word];
    let added = previous + partialWords[word];
    let total = added + carry;
    (*sum)[word] = total;
    carry = u32(added < previous || total < added);
  }
}

fn roundAreaSignedSum(sum: ptr<function, AreaSignedSum>, flushUnderflow: bool) -> f32 {
  let signBit = (*sum)[AREA_SIGNED_SUM_WORD_COUNT - 1u] & 0x80000000u;
  let negative = signBit != 0u;
  let signMask = select(0u, 0xffffffffu, negative);
  var carry = u32(negative);
  var leadingWord = 0u;
  var leadingIndex = 0u;
  var lowerWord = 0u;
  var lowerSticky = 0u;
  var earlierWords = 0u;
  var previous = 0u;
  for (var word = 0u; word < AREA_SIGNED_SUM_WORD_COUNT; word++) {
    let inverted = (*sum)[word] ^ signMask;
    let magnitude = inverted + carry;
    carry = u32(magnitude < inverted);
    if (magnitude != 0u) {
      leadingWord = magnitude;
      leadingIndex = word;
      lowerWord = previous;
      lowerSticky = earlierWords;
    }
    earlierWords |= previous;
    previous = magnitude;
  }
  if (leadingWord == 0u) { return 0.0; }

  let shift = countLeadingZeros(leadingWord);
  // Halve the doubled sum by interpreting the same word array in units of 2^-299.
  let exponent = i32(32u * leadingIndex + 31u - shift) - 299;
  // A subnormal projection squares to zero. Withhold nonzero subnormal signed areas.
  if (exponent < -126) { return select(getNaN(), 0.0, flushUnderflow); }
  if (exponent > 127) { return getNaN(); }
  var aligned = leadingWord << shift;
  if (shift != 0u) { aligned |= lowerWord >> (32u - shift); }
  let leading = aligned >> 8u;
  let remainder = aligned & 255u;
  let sticky = (lowerWord << shift) | lowerSticky;
  let roundUp = remainder > 128u ||
    (remainder == 128u && (sticky != 0u || (leading & 1u) != 0u));
  // Addition carries into the exponent when rounding a full significand up.
  let bits = (u32(exponent + 127) << 23u) + (leading & 0x7fffffu) + u32(roundUp);
  return bitcast<f32>(signBit | bits);
}
`;
