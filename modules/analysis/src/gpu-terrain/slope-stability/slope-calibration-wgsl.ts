// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Applies band calibration with a binary32 round-to-nearest-even after each operation. */
export const SLOPE_CALIBRATION_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn slopeCalibrationExponent(word: u32) -> i32 {
  return i32(max((word >> 23u) & 255u, 1u)) - 150;
}

fn slopeCalibrationSignificand(word: u32) -> u32 {
  let implicitBit = select(0u, 0x00800000u, (word & 0x7f800000u) != 0u);
  return implicitBit | (word & 0x007fffffu);
}

// magnitude * 2^exponent, with at most 48 significant bits.
fn roundSlopeCalibrationWord(magnitude: vec2u, exponent: i32, signWord: u32) -> u32 {
  if (all(magnitude == vec2u(0u))) { return signWord; }
  let leadingBit = select(firstLeadingBit(magnitude.y), 32u + firstLeadingBit(magnitude.x),
    magnitude.x != 0u);
  // Keep 24 significant bits in normal results and use the fixed 2^-149 step for subnormals.
  let discardedCount = max(i32(leadingBit) - 23, -149 - exponent);
  if (discardedCount >= 64) { return signWord; }
  var significand: u32;
  if (discardedCount > 0) {
    let shift = u32(discardedCount);
    significand = shiftRightUint64(magnitude, shift).y;
    let truncated = shiftLeftUint64(vec2u(0u, significand), shift);
    let discarded = subtractUint64(magnitude, truncated);
    let halfway = shiftLeftUint64(vec2u(0u, 1u), shift - 1u);
    let order = compareUint64(discarded, halfway);
    significand += u32(order > 0 || (order == 0 && (significand & 1u) != 0u));
  } else {
    significand = magnitude.y << u32(-discardedCount);
  }
  let biasedExponent = exponent + discardedCount + 150;
  if (biasedExponent >= 255) { return signWord | 0x7f800000u; }
  // Include the implicit bit through addition. A rounding carry can advance the exponent.
  return signWord | ((u32(biasedExponent - 1) << 23u) + significand);
}

fn calibrateSlopeWord(rawWord: u32, scaleWord: u32, offsetWord: u32) -> u32 {
  // Integer product and rounding make the multiply observable before the add. WGSL permits
  // native multiply-add fusion and does not require native arithmetic to round to nearest.
  let product = multiplyUint32Wide(
    slopeCalibrationSignificand(rawWord), slopeCalibrationSignificand(scaleWord));
  let productWord = roundSlopeCalibrationWord(product,
    slopeCalibrationExponent(rawWord) + slopeCalibrationExponent(scaleWord),
    (rawWord ^ scaleWord) & 0x80000000u);
  if ((productWord & 0x7f800000u) == 0x7f800000u) { return productWord; }
  let productLarger = (productWord & 0x7fffffffu) >= (offsetWord & 0x7fffffffu);
  let larger = select(offsetWord, productWord, productLarger);
  let smaller = select(productWord, offsetWord, productLarger);
  let largerExponent = slopeCalibrationExponent(larger);
  // Reserve guard, round and sticky bits. Close subtraction is exact at this alignment.
  let shift = min(u32(largerExponent - slopeCalibrationExponent(smaller)), 31u);
  let largerSignificand = slopeCalibrationSignificand(larger) << 3u;
  let smallerSignificand = slopeCalibrationSignificand(smaller) << 3u;
  let sticky = u32((smallerSignificand & ((1u << shift) - 1u)) != 0u);
  let aligned = (smallerSignificand >> shift) | sticky;
  let sameSign = ((larger ^ smaller) & 0x80000000u) == 0u;
  let magnitude = select(largerSignificand - aligned, largerSignificand + aligned, sameSign);
  if (magnitude == 0u && !sameSign) { return 0u; }
  return roundSlopeCalibrationWord(vec2u(0u, magnitude), largerExponent - 3, larger & 0x80000000u);
}
`;
