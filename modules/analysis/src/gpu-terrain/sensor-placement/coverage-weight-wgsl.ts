// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {COVERAGE_WEIGHT_LIMB_COUNT} from './coverage-placement-parameters';

/**
 * Exact sum in units of 2^-123 for weighted coverage, or ones without a weight view. The
 * lowest supported float32 exponent is -100 and its significand has 24 bits. The total
 * is at most 2^120 (2^20 targets of weight 2^100), so bit 243 fits in eight uint32 words.
 */
export const COVERAGE_WEIGHT_WGSL = /* wgsl */ `
const WEIGHT_LIMB_COUNT = ${COVERAGE_WEIGHT_LIMB_COUNT}u;
struct CoverageWeight {
  words: array<u32, WEIGHT_LIMB_COUNT>,
}

fn addCoverageWeights(first: CoverageWeight, second: CoverageWeight) -> CoverageWeight {
  var result = first;
  var addend = second;
  var carry = 0u;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    let word = result.words[limb];
    let sum = word + addend.words[limb];
    let withCarry = sum + carry;
    carry = select(0u, 1u, sum < word || withCarry < sum);
    result.words[limb] = withCarry;
  }
  return result;
}
`;

export const WEIGHTED_COVERAGE_WORD_WGSL = /* wgsl */ `
fn getWordWeight(visible: u32, word: u32) -> CoverageWeight {
  var bits = visible;
  var total: CoverageWeight;
  // A packed word has at most 32 visible targets.
  while (bits != 0u) {
    let bit = firstTrailingBit(bits);
    bits &= bits - 1u;
    let weightBits = bitcast<u32>(weights[weightsOffset + word * 32u + bit]);
    if ((weightBits & 0x7fffffffu) == 0u) { continue; }
    // The biased exponent of 2^-100 is 27. At that exponent the mantissa needs no shift.
    let shift = (weightBits >> 23u) - 27u;
    let mantissa = (weightBits & 0x7fffffu) | 0x800000u;
    let wordShift = shift % 32u;
    var low = mantissa << wordShift;
    var high = select(mantissa >> ((32u - wordShift) % 32u), 0u, wordShift == 0u);
    for (var limb = shift / 32u; limb < WEIGHT_LIMB_COUNT && (low | high) != 0u; limb++) {
      let sum = total.words[limb] + low;
      low = high + select(0u, 1u, sum < total.words[limb]);
      high = 0u;
      total.words[limb] = sum;
    }
  }
  return total;
}
`;

export const UNIT_COVERAGE_WORD_WGSL = /* wgsl */ `
fn getWordWeight(visible: u32, word: u32) -> CoverageWeight {
  var total: CoverageWeight;
  total.words[0] = countOneBits(visible);
  return total;
}
`;

export const COVERAGE_WEIGHT_TREE_WGSL = /* wgsl */ `
var<workgroup> coverageWeights: array<CoverageWeight, WORKGROUP_SIZE>;
`;

/** Requires a local `partialSum` and a cooperative workgroup. */
export const REDUCE_COVERAGE_WEIGHTS_WGSL = /* wgsl */ `
  coverageWeights[localInvocationIndex] = partialSum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (localInvocationIndex < stride) {
      coverageWeights[localInvocationIndex] = addCoverageWeights(
        coverageWeights[localInvocationIndex], coverageWeights[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
`;

export const LOAD_COVERAGE_WEIGHT_WGSL = /* wgsl */ `
fn loadCoverageWeight(weightIndex: u32) -> CoverageWeight {
  var value: CoverageWeight;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    value.words[limb] = weightInput[weightInputOffset + weightIndex * WEIGHT_LIMB_COUNT + limb];
  }
  return value;
}
`;

export const STORE_COVERAGE_WEIGHT_WGSL = /* wgsl */ `
fn storeCoverageWeight(weightIndex: u32, weight: CoverageWeight) {
  var value = weight;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    weightOutput[weightOutputOffset + weightIndex * WEIGHT_LIMB_COUNT + limb] = value.words[limb];
  }
}
`;

export const COMPARE_COVERAGE_WEIGHTS_WGSL = /* wgsl */ `
fn compareCoverageRatios(first: CoverageWeight, second: CoverageWeight,
    firstCost: u32, secondCost: u32) -> i32 {
  var left = first;
  var right = second;
  for (var end = WEIGHT_LIMB_COUNT; end > 0u; end--) {
    let limb = end - 1u;
    if (left.words[limb] != right.words[limb]) {
      return select(-1i, 1i, left.words[limb] > right.words[limb]);
    }
  }
  return 0i;
}
`;

// Each cross-product has at most 268 bits. Compare the eight low words as they are
// produced, then the ninth carried word. Every more-significant difference overrides
// the order of the less-significant words.
export const COMPARE_COST_WEIGHTED_COVERAGE_WGSL =
  UINT64_WGSL +
  /* wgsl */ `
fn compareCoverageRatios(first: CoverageWeight, second: CoverageWeight,
    firstCost: u32, secondCost: u32) -> i32 {
  var left = first;
  var right = second;
  var leftCarry = 0u;
  var rightCarry = 0u;
  var order = 0i;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    let leftProduct = addUint64(multiplyUint32Wide(left.words[limb], secondCost), vec2u(0u, leftCarry));
    let rightProduct = addUint64(multiplyUint32Wide(right.words[limb], firstCost), vec2u(0u, rightCarry));
    leftCarry = leftProduct.x;
    rightCarry = rightProduct.x;
    if (leftProduct.y != rightProduct.y) {
      order = select(-1i, 1i, leftProduct.y > rightProduct.y);
    }
  }
  if (leftCarry != rightCarry) { return select(-1i, 1i, leftCarry > rightCarry); }
  return order;
}
`;

/** Builds the float32 bit pattern with round-to-nearest, ties-to-even. All nonzero results are normal. */
export const ROUND_COVERAGE_WEIGHT_WGSL = /* wgsl */ `
fn roundCoverageWeight(weight: CoverageWeight) -> f32 {
  var value = weight;
  for (var end = WEIGHT_LIMB_COUNT; end > 0u; end--) {
    let limb = end - 1u;
    let highWord = value.words[limb];
    if (highWord == 0u) { continue; }
    let highBit = limb * 32u + firstLeadingBit(highWord);
    let exponentBits = u32(i32(highBit) + WEIGHT_UNIT_EXPONENT + 127i) << 23u;
    if (highBit <= 23u) {
      let mantissa = value.words[0] << (23u - highBit);
      return bitcast<f32>(exponentBits + (mantissa & 0x7fffffu));
    }
    let shift = highBit - 23u;
    let lowLimb = shift / 32u;
    let lowShift = shift % 32u;
    var mantissa = value.words[lowLimb] >> lowShift;
    if (lowShift != 0u && lowLimb + 1u < WEIGHT_LIMB_COUNT) {
      mantissa |= value.words[lowLimb + 1u] << (32u - lowShift);
    }
    let halfLimb = (shift - 1u) / 32u;
    let halfMask = 1u << ((shift - 1u) % 32u);
    let halfway = (value.words[halfLimb] & halfMask) != 0u;
    var sticky = (value.words[halfLimb] & (halfMask - 1u)) != 0u;
    for (var lower = 0u; lower < halfLimb; lower++) {
      sticky = sticky || value.words[lower] != 0u;
    }
    let roundUp = halfway && (sticky || (mantissa & 1u) != 0u);
    // Carry out of the rounded mantissa increments the exponent.
    return bitcast<f32>(exponentBits + (mantissa & 0x7fffffu) + select(0u, 1u, roundUp));
  }
  return 0.0;
}
`;
