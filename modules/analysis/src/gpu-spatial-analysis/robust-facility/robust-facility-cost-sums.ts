// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {DECODE_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const ROBUST_FACILITY_COST_WORKGROUP_SIZE = 256;
const COST_WORD_COUNT = 14;
export const ROBUST_FACILITY_COST_WORKGROUP_BYTES =
  ROBUST_FACILITY_COST_WORKGROUP_SIZE * COST_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;

/**
 * Tail state is [count, fractionNumerator, fractionShift]. Keep ceil(tail mass) full rows and
 * subtract the fractional excess from the last row. This representation preserves small alpha
 * as well as a tail just above an integer. A count of zero marks an invalid submission.
 */
export const ROBUST_FACILITY_TAIL_WGSL = /* wgsl */ `
fn getRobustTail(alphaBits: u32, scenarioCount: u32) -> vec3u {
  let exponentBits = (alphaBits >> 23u) & 0xffu;
  let significand = (alphaBits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let shift = 150u - max(1u, exponentBits);
  // 24 significand bits times at most 256 scenarios fit in one u32.
  let product = significand * scenarioCount;
  var whole = 0u;
  var fraction = product;
  if (shift < 32u) {
    whole = product >> shift;
    fraction = product & ((1u << shift) - 1u);
  }
  let count = scenarioCount - whole;
  // A tail fitting within one scenario is exactly the largest cost.
  return vec3u(count, select(fraction, 0u, count == 1u), shift);
}
`;

/**
 * Signed two's-complement numerators in units of 2^-298. Products of two binary32 values
 * and full costs share this lattice. At most 256 terms of magnitude 2^118 put the highest
 * magnitude bit at 424, leaving room in 448 bits for sign and division. The denominator is
 * in units of 2^-149. Divide the integers and round the published score once, ties to even.
 */
export const ROBUST_FACILITY_COST_SUM_WGSL = /* wgsl */ `
${UINT64_WGSL}
${DECODE_ORDERED_KEY_WGSL}

const ROBUST_COST_WORD_COUNT: u32 = ${COST_WORD_COUNT}u;
alias RobustCostWords = array<u32, ROBUST_COST_WORD_COUNT>;
var<workgroup> costSumTree: array<RobustCostWords, ${ROBUST_FACILITY_COST_WORKGROUP_SIZE}>;

fn combineRobustCostWords(left: RobustCostWords, right: RobustCostWords, subtract: bool) -> RobustCostWords {
  var result: RobustCostWords;
  let flip = select(0u, 0xffffffffu, subtract);
  var carry = select(0u, 1u, subtract);
  for (var word = 0u; word < ROBUST_COST_WORD_COUNT; word++) {
    let partial = left[word] + (right[word] ^ flip);
    let total = partial + carry;
    carry = select(0u, 1u, partial < left[word] || total < partial);
    result[word] = total;
  }
  return result;
}

fn shiftRobustCostWords(value: RobustCostWords, shift: u32) -> RobustCostWords {
  var result: RobustCostWords;
  let wordShift = shift / 32u;
  let bitShift = shift % 32u;
  for (var word = wordShift; word < ROBUST_COST_WORD_COUNT; word++) {
    let inputWord = word - wordShift;
    result[word] = value[inputWord] << bitShift;
    if (inputWord > 0u && bitShift > 0u) {
      result[word] = result[word] | (value[inputWord - 1u] >> (32u - bitShift));
    }
  }
  return result;
}

fn getRobustShiftedProduct(product: vec2u, shift: u32) -> RobustCostWords {
  var words: RobustCostWords;
  let word = shift / 32u;
  let bit = shift % 32u;
  // The largest starting word is 12. A nonzero high product starts at word 11 or lower.
  words[word] = product.y << bit;
  words[word + 1u] = product.x << bit;
  if (bit != 0u) {
    words[word + 1u] = words[word + 1u] | (product.y >> (32u - bit));
    if (word + 2u < ROBUST_COST_WORD_COUNT) {
      words[word + 2u] = product.x >> (32u - bit);
    }
  }
  return words;
}

fn getRobustCostTerm(key: u32, fraction: u32, fractionShift: u32) -> RobustCostWords {
  let bits = bitcast<u32>(decodeOrderedKey(key));
  let exponentBits = (bits >> 23u) & 0xffu;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let shift = 149u + max(1u, exponentBits) - 1u;
  let cost = getRobustShiftedProduct(vec2u(0u, significand), shift);
  var zero: RobustCostWords;
  var magnitude = cost;
  if (fraction != 0u) {
    let excess = getRobustShiftedProduct(multiplyUint32Wide(significand, fraction), shift - fractionShift);
    magnitude = combineRobustCostWords(cost, excess, true);
  }
  if ((bits >> 31u) != 0u) {
    return combineRobustCostWords(zero, magnitude, true);
  }
  return magnitude;
}

fn compareRobustCostWords(left: RobustCostWords, right: RobustCostWords) -> i32 {
  for (var remaining = ROBUST_COST_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (left[word] != right[word]) {
      return select(-1i, 1i, left[word] > right[word]);
    }
  }
  return 0i;
}

fn getRobustLeadingBit(value: RobustCostWords) -> u32 {
  for (var remaining = ROBUST_COST_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (value[word] != 0u) {
      return 32u * word + firstLeadingBit(value[word]);
    }
  }
  return 0u;
}

fn roundRobustCostRatio(sum: RobustCostWords, denominator: RobustCostWords) -> f32 {
  var zero: RobustCostWords;
  let sign = sum[ROBUST_COST_WORD_COUNT - 1u] & 0x80000000u;
  var remainder = sum;
  if (sign != 0u) {
    remainder = combineRobustCostWords(zero, sum, true);
  }
  if (compareRobustCostWords(remainder, denominator) < 0i) {
    return 0.0;
  }
  var leading = getRobustLeadingBit(remainder) - getRobustLeadingBit(denominator);
  if (compareRobustCostWords(remainder, shiftRobustCostWords(denominator, leading)) < 0i) {
    leading = leading - 1u;
  }
  // Work in units of 2^-149, then scale the divisor to the place of the last significand bit.
  var unitShift = max(23u, leading) - 23u;
  var significand = 0u;
  for (var place = leading + 1u; place > unitShift; place--) {
    let bit = place - 1u;
    let divisor = shiftRobustCostWords(denominator, bit);
    if (compareRobustCostWords(remainder, divisor) >= 0i) {
      remainder = combineRobustCostWords(remainder, divisor, true);
      significand = significand | (1u << (bit - unitShift));
    }
  }
  let roundingDivisor = shiftRobustCostWords(denominator, unitShift);
  let halfComparison = compareRobustCostWords(shiftRobustCostWords(remainder, 1u), roundingDivisor);
  if (halfComparison > 0i || (halfComparison == 0i && (significand & 1u) != 0u)) {
    significand = significand + 1u;
  }
  if (significand < 0x800000u) {
    // The same portable policy applies to all published scores: subnormal outputs become +0.
    return 0.0;
  }
  if (significand == 0x1000000u) {
    significand = significand >> 1u;
    unitShift = unitShift + 1u;
  }
  let exponentBits = (1u + unitShift) << 23u;
  return bitcast<f32>(sign | exponentBits | (significand & 0x7fffffu));
}
`;
