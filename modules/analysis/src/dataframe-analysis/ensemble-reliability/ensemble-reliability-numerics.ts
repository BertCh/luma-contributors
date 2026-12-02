// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  DECODE_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE,
  MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE,
  MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH
} from './ensemble-reliability-parameters';

export const ENSEMBLE_RELIABILITY_RANK_TIE_PURPOSE = PHILOX_PURPOSES.ensembleReliabilityRankTie.id;

export const ENSEMBLE_RELIABILITY_SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn validReliabilitySettings(thresholdWord: u32, widthWord: u32, significanceWord: u32) -> bool {
  let width = bitcast<f32>(widthWord);
  let significance = bitcast<f32>(significanceWord);
  return (thresholdWord & 0x7f800000u) != 0x7f800000u
    && isFiniteValue(width) && width >= ${MINIMUM_ENSEMBLE_RELIABILITY_SPREAD_BIN_WIDTH}
    && width <= ${MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE}.0
    && isFiniteValue(significance) && significance >= ${MINIMUM_ENSEMBLE_RELIABILITY_SIGNIFICANCE}
    && significance < 1.0;
}
`;

/** Rank by float32 bit order, treating both zeros as equal. */
export const ENSEMBLE_RELIABILITY_ORDER_WGSL = /* wgsl */ `
fn getReliabilityValueKey(word: u32) -> u32 {
  if ((word & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(word ^ 0x80000000u, ~word, (word & 0x80000000u) != 0u);
}
`;

export const ENSEMBLE_RELIABILITY_TOTAL_WGSL = /* wgsl */ `
// Fourteen signed base-2^16 limbs cover the exact float32 grid (unit 2^-149) up to
// a weighted score numerator of 2^65. The sum of absolute weights is at most 2^15,
// even for the empirical score with 128 members. A raw limb holds at most 2^15 * 65535
// units in magnitude. Carries in [-32768, 32767] also fit in i32 when added to a limb.
const RELIABILITY_LIMB_COUNT: u32 = 14u;
alias ReliabilityTotal = array<i32, RELIABILITY_LIMB_COUNT>;

fn addReliabilityValue(total: ptr<function, ReliabilityTotal>, bits: u32, weight: i32) {
  let magnitude = bits & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let offset = max(exponent, 1u) - 1u;
  let limb = offset / 16u;
  let shift = offset % 16u;
  let signedWeight = select(weight, -weight, bits >> 31u != 0u);
  let shifted = significand << shift;
  (*total)[limb] += signedWeight * i32(shifted & 0xffffu);
  (*total)[limb + 1u] += signedWeight * i32(shifted >> 16u);
  if (shift > 8u) {
    (*total)[limb + 2u] += signedWeight * i32(significand >> (32u - shift));
  }
}

fn getReliabilityQuotient(total: ptr<function, ReliabilityTotal>, divisor: f32) -> f32 {
  var carry = 0i;
  for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
    carry = ((*total)[limb] + carry) >> 16u;
  }
  let sign = select(1i, -1i, carry < 0i);
  // Carry the magnitude and keep the three most significant limbs, without materializing a
  // second array. This delays float conversion until every signed term has been combined.
  var highestLimb = 0u;
  var leading = vec3<u32>(0u);
  var previous = vec2<u32>(0u);
  carry = 0i;
  for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
    let units = sign * (*total)[limb] + carry;
    carry = units >> 16u;
    let digit = bitcast<u32>(units) & 0xffffu;
    if (digit != 0u) {
      highestLimb = limb;
      leading = vec3<u32>(digit, previous);
    }
    previous = vec2<u32>(digit, previous.x);
  }
  if (leading.x == 0u) { return 0.0; }
  let significand = f32(leading.x) + ldexp(f32(leading.y), -16) + ldexp(f32(leading.z), -32);
  let highestBit = firstLeadingBit(leading.x);
  let fraction = ldexp(significand, -i32(highestBit)) / divisor;
  let exponent = i32(highestLimb * 16u + highestBit) - 149i;
  return f32(sign) * ldexp(fraction, exponent);
}
`;

export const ENSEMBLE_RELIABILITY_CELL_WGSL = /* wgsl */ `
${PHILOX_WGSL}
${ENSEMBLE_RELIABILITY_ORDER_WGSL}
${DECODE_ORDERED_KEY_WGSL}
${ENSEMBLE_RELIABILITY_TOTAL_WGSL}

fn validReliabilityValue(word: u32) -> bool {
  return (word & 0x7fffffffu) <= bitcast<u32>(${MAXIMUM_ENSEMBLE_RELIABILITY_MAGNITUDE}.0);
}

fn getReliabilityAverage(total: ptr<function, ReliabilityTotal>) -> f32 {
  return getReliabilityQuotient(total, f32(MEMBER_COUNT));
}

// Rejection sampling removes modulo bias. One Philox block supplies four candidates;
// report a rejected cell if all four land in the short residue (less than 2^-99 probability).
fn getReliabilityRank(cell: u32, seed: u32, below: u32, tied: u32) -> u32 {
  if (tied == 0u) { return below; }
  let choices = tied + 1u;
  let rejectionSize = (0xffffffffu - choices + 1u) % choices;
  let words = philox4x32(vec4<u32>(cell, 0u, 0u, 0u), vec2<u32>(seed, RANK_TIE_PURPOSE));
  for (var candidate = 0u; candidate < 4u; candidate++) {
    let word = words[candidate];
    if (word >= rejectionSize) { return below + word % choices; }
  }
  return INVALID_RANK;
}

fn getGaussianCRPS(error: f32, spread: f32) -> f32 {
  const INVERSE_SQRT_PI: f32 = 0.5641895835477563;
  if (spread == 0.0 || error >= 10.0 * spread) {
    return error - spread * INVERSE_SQRT_PI;
  }
  let standardized = error / spread;
  let erf = 1.0 - erfcValue(standardized * 0.7071067811865476);
  let densityTerm = 0.7978845608028654 * exp(-0.5 * standardized * standardized);
  return max(0.0, error * erf + spread * (densityTerm - INVERSE_SQRT_PI));
}
`;
