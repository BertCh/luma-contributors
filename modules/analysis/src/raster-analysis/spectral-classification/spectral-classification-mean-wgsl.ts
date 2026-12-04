// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {REPRESENTATION_ERROR_EXACT_WGSL} from '../representation-error/representation-error-exact-wgsl';
import {
  SPECTRAL_MEAN_DIGIT_COUNT,
  SPECTRAL_MEAN_PARTITION_COUNT
} from './spectral-classification-parameters';

const SPECTRAL_MEAN_LAYOUT_WGSL = /* wgsl */ `
const MEAN_DIGIT_COUNT = ${SPECTRAL_MEAN_DIGIT_COUNT}u;
const MEAN_PARTITION_COUNT = ${SPECTRAL_MEAN_PARTITION_COUNT}u;

fn getDigitBase(classIndex: u32, partitionIndex: u32) -> u32 {
  return meanDigitsOffset + (classIndex * MEAN_PARTITION_COUNT + partitionIndex) * MEAN_DIGIT_COUNT;
}
`;

// Add the stored finite f32 significand as at most four base-256 digits in units of 2^-149.
// A digit's absolute total or any intermediate atomic prefix is at most 255 * 2^20.
export const SPECTRAL_MEAN_ACCUMULATE_WGSL = /* wgsl */ `
${SPECTRAL_MEAN_LAYOUT_WGSL}

fn addSpectralMeanSample(classIndex: u32, partitionIndex: u32, value: f32) {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(1u, exponent) - 1u;
  let base = getDigitBase(classIndex, partitionIndex) + shift / 8u;
  let packed = significand << (shift % 8u);
  let sign = select(1i, -1i, (bits & 0x80000000u) != 0u);
  for (var digit = 0u; digit < 4u; digit++) {
    let contribution = i32((packed >> (8u * digit)) & 255u) * sign;
    if (contribution != 0i) { atomicAdd(&meanDigits[base + digit], contribution); }
  }
}
`;

// Translate the signed digits to the shared exact-mean representation in units of 2^-298.
// The digit carry makes every written byte nonnegative, with -1 as the final carry for a
// negative sum. Extend that sign before the shared unsigned division and float32 rounding.
export const SPECTRAL_MEAN_FINALIZE_WGSL = /* wgsl */ `
${SPECTRAL_MEAN_LAYOUT_WGSL}
${REPRESENTATION_ERROR_EXACT_WGSL}

const FIRST_MEAN_BIT = EXACT_UNIT_OFFSET - 149u;
const MEAN_SIGN_BIT = FIRST_MEAN_BIT + MEAN_DIGIT_COUNT * 8u;

fn getSpectralMeanBits(classIndex: u32, count: u32) -> u32 {
  var exactSum: ExactErrorWords;
  var carry = 0i;
  for (var digit = 0u; digit < MEAN_DIGIT_COUNT; digit++) {
    var combined = carry;
    for (var partitionIndex = 0u; partitionIndex < MEAN_PARTITION_COUNT; partitionIndex++) {
      combined += meanDigits[getDigitBase(classIndex, partitionIndex) + digit];
    }
    let digitValue = bitcast<u32>(combined) & 255u;
    carry = (combined - i32(digitValue)) / 256i;
    let bitIndex = FIRST_MEAN_BIT + digit * 8u;
    let wordIndex = bitIndex / 32u;
    let wordShift = bitIndex % 32u;
    exactSum[wordIndex] |= digitValue << wordShift;
    if (wordShift > 24u) {
      exactSum[wordIndex + 1u] |= digitValue >> (32u - wordShift);
    }
  }
  if (carry < 0i) {
    exactSum[MEAN_SIGN_BIT / 32u] |= ~((1u << (MEAN_SIGN_BIT % 32u)) - 1u);
    for (var wordIndex = MEAN_SIGN_BIT / 32u + 1u; wordIndex < EXACT_WORD_COUNT; wordIndex++) {
      exactSum[wordIndex] = 0xffffffffu;
    }
  }
  return encodeExactMean(exactSum, count);
}
`;
