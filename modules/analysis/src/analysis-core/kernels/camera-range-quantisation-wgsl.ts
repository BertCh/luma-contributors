// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from './uint64-wgsl';

/**
 * Rounds a finite camera measurement to the nearest bin, with exact half ties up.
 * Encodes the selected bin's exact product as float32 with round-to-nearest-even.
 * Call with an enabled resolution within the camera's validated bounds.
 * @internal
 */
export const CAMERA_RANGE_QUANTISATION_WGSL = /* wgsl */ `
${UINT64_WGSL}
const MAXIMUM_QUANTISATION_SHIFT: u32 = 25u;

fn quantiseSensorDepth(depth: f32, resolution: f32) -> f32 {
  if (depth < 0.5 * resolution) { return 0.0; }
  // When the bin spacing is below the smaller adjacent float32 spacing, rounding
  // the nearest bin back to float32 returns this same depth.
  if (resolution < depth * (1.0 / 16777216.0)) { return depth; }

  // Both inputs are positive and normal. Compute floor(2 * depth / resolution)
  // with their represented significands, so float32 division cannot invent a tie.
  let depthBits = bitcast<u32>(depth);
  let resolutionBits = bitcast<u32>(resolution);
  let resolutionExponent = resolutionBits >> 23u;
  let shift = ((depthBits >> 23u) + 1u) - resolutionExponent;
  let depthSignificand = (depthBits & 0x7fffffu) | 0x800000u;
  let resolutionSignificand = (resolutionBits & 0x7fffffu) | 0x800000u;
  let initialShift = min(shift, 8u);
  let numerator = depthSignificand << initialShift;
  var doubledBins = numerator / resolutionSignificand;
  var remainder = numerator % resolutionSignificand;
  // The ratio is at most 2^24. The maximum shift is 25, leaving at most 17 bits.
  for (var bitIndex = initialShift; bitIndex < MAXIMUM_QUANTISATION_SHIFT; bitIndex++) {
    if (bitIndex >= shift) { break; }
    remainder <<= 1u;
    let carries = remainder >= resolutionSignificand;
    doubledBins = (doubledBins << 1u) | u32(carries);
    remainder -= select(0u, resolutionSignificand, carries);
  }
  let nearestBin = (doubledBins + 1u) >> 1u;
  // WGSL multiplication can round in either direction, which can move a depth
  // across a clipping plane. The exact product is nonzero and less than 2^48.
  let product = multiplyUint32Wide(nearestBin, resolutionSignificand);
  let leadingBit = select(firstLeadingBit(product.y), 32u + firstLeadingBit(product.x),
    product.x != 0u);
  let discardedCount = leadingBit - 23u;
  var significand = shiftRightUint64(product, discardedCount).y;
  if (discardedCount > 0u) {
    // At most 24 bits are discarded, all from the low word.
    let discarded = product.y & ((1u << discardedCount) - 1u);
    let halfway = 1u << (discardedCount - 1u);
    if (discarded > halfway || (discarded == halfway && (significand & 1u) != 0u)) {
      significand += 1u;
    }
  }
  // Moving the binary point adds discardedCount to the exponent. A rounding carry
  // out of the 24-bit significand increments the encoded exponent through addition.
  let exponent = resolutionExponent + discardedCount;
  return bitcast<f32>((exponent << 23u) + (significand - 0x800000u));
}
`;
