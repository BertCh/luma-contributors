// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';

// The stacked storage limit and two-snapshot minimum allow at most 2^22 cells per slice.
// Each signed base-256 bin is bounded by 255 * 2^22, plus a carry below 2^22. The exact sum
// needs at most 299 magnitude bits in units of 2^-149. The last word counts valid curls.
const VORTICITY_BIN_COUNT = 38;
export const VORTICITY_STATISTICS_LENGTH = VORTICITY_BIN_COUNT + 1;
export const VORTICITY_WORKGROUP_SIZE = 256;

export function getVorticityAccumulationWGSL(cellCount: number): string {
  return /* wgsl */ `
const CELL_COUNT: u32 = ${cellCount}u;
override SLICE_INDEX: u32;
var<workgroup> groupStatistics: array<atomic<i32>, ${VORTICITY_STATISTICS_LENGTH}>;
`;
}

export const ACCUMULATE_VORTICITY_BODY = /* wgsl */ `
  if (index < INVOCATION_COUNT) {
    let word = bitcast<u32>(field[fieldOffset + 2u * ((2u * SLICE_INDEX + 1u) * CELL_COUNT + index)]);
    let exponent = (word >> 23u) & 255u;
    if (exponent != 255u) {
      let shift = max(exponent, 1u) - 1u;
      let firstBin = shift / 8u;
      let significand = ((word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u)) << (shift % 8u);
      let sign = select(1i, -1i, (word >> 31u) != 0u);
      for (var digit = 0u; digit < 4u; digit++) {
        let contribution = (significand >> (8u * digit)) & 255u;
        if (contribution != 0u) {
          atomicAdd(&groupStatistics[firstBin + digit], sign * i32(contribution));
        }
      }
      atomicAdd(&groupStatistics[${VORTICITY_BIN_COUNT}u], 1i);
    }
  }
  workgroupBarrier();
  // Merge at most one update per bin per workgroup into the shared slice statistics.
  if (localInvocationIndex < ${VORTICITY_STATISTICS_LENGTH}u) {
    let total = atomicLoad(&groupStatistics[localInvocationIndex]);
    if (total != 0i) { atomicAdd(&vorticityStatistics[vorticityStatisticsOffset + localInvocationIndex], total); }
  }
`;

export const PUBLISH_VORTICITY_MEAN_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
override SLICE_INDEX: u32;
const BIN_COUNT: u32 = ${VORTICITY_BIN_COUNT}u;

fn getCarry(value: i32) -> i32 {
  // Strip the nonnegative low byte so signed division rounds towards negative infinity.
  return (value - i32(bitcast<u32>(value) & 255u)) / 256i;
}

fn getVorticityMean() -> f32 {
  let validCount = u32(vorticityStatistics[vorticityStatisticsOffset + BIN_COUNT]);
  if (validCount == 0u) { return getNaN(); }

  var carry = 0i;
  for (var bin = 0u; bin < BIN_COUNT; bin++) {
    carry = getCarry(vorticityStatistics[vorticityStatisticsOffset + bin] + carry);
  }
  let negative = carry < 0i;
  let sign = select(1i, -1i, negative);
  let signWord = select(0u, 0x80000000u, negative);
  var magnitude: array<u32, ${VORTICITY_BIN_COUNT}>;
  carry = 0i;
  for (var bin = 0u; bin < BIN_COUNT; bin++) {
    let value = sign * vorticityStatistics[vorticityStatisticsOffset + bin] + carry;
    magnitude[bin] = bitcast<u32>(value) & 255u;
    carry = getCarry(value);
  }

  // Divide in integer arithmetic before rounding. Keep the four leading quotient bytes and
  // remember whether later bytes or the remainder make a halfway case strictly larger.
  var remainder = 0u;
  var window = 0u;
  var highestBin = 0u;
  var byteCount = 0u;
  var sticky = false;
  for (var left = BIN_COUNT; left > 0u; left--) {
    let dividend = (remainder << 8u) | magnitude[left - 1u];
    let quotient = dividend / validCount;
    remainder = dividend % validCount;
    if (byteCount == 0u) {
      if (quotient == 0u) { continue; }
      highestBin = left - 1u;
    }
    if (byteCount < 4u) {
      window = (window << 8u) | quotient;
      byteCount++;
    } else {
      sticky = sticky || quotient != 0u;
    }
  }

  if (byteCount < 4u) {
    // Below 2^24 units of 2^-149, the encoded magnitude equals the count of units.
    let doubledRemainder = 2u * remainder;
    let roundUp = doubledRemainder > validCount ||
      (doubledRemainder == validCount && (window & 1u) != 0u);
    return bitcast<f32>(signWord | (window + u32(roundUp)));
  }
  let leadingBit = firstLeadingBit(window);
  let shift = leadingBit - 23u;
  let significand = window >> shift;
  let halfway = 1u << (shift - 1u);
  let discarded = window & ((1u << shift) - 1u);
  let roundUp = discarded > halfway ||
    (discarded == halfway && (sticky || remainder != 0u || (significand & 1u) != 0u));
  let exponent = 8u * (highestBin - 3u) + leadingBit - 22u;
  let word = (exponent << 23u) | (significand & 0x7fffffu);
  return bitcast<f32>(signWord | (word + u32(roundUp)));
}
`;

export const PUBLISH_VORTICITY_MEAN_BODY = /* wgsl */ `
  meanVorticity[meanVorticityOffset + SLICE_INDEX] = getVorticityMean();
`;
