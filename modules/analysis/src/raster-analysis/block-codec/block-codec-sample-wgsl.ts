// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * WGSL for random access to one compressed cell. Call
 * `getRasterBlockCodecAddress(column, row, blockColumns)` with an in-bounds coordinate. Its
 * `x` is the block index and its `y` is the 0–15 slot in the block. Load the four consecutive
 * uint32 words at `4u * address.x` relative to the compressed view, then call
 * `sampleRasterBlockCodec(blockWords, address.y)`. The returned `valueBits` is the decoded
 * binary32 representation, including a quiet NaN for nodata, and `validity` is zero or one.
 * Float consumers can use `bitcast<f32>(sample.valueBits)`. The integer result also preserves
 * subnormals and the canonical nodata bits through a storage-buffer write.
 */
export const RASTER_BLOCK_CODEC_SAMPLE_WGSL = /* wgsl */ `
const RASTER_BLOCK_CODEC_SIGN_BIT: u32 = 0x80000000u;
const RASTER_BLOCK_CODEC_MAGNITUDE_MASK: u32 = 0x7fffffffu;
const RASTER_BLOCK_CODEC_FINITE_LIMIT: u32 = 0x7f800000u;
const RASTER_BLOCK_CODEC_MAXIMUM_FINITE: u32 = 0x7f7fffffu;
const RASTER_BLOCK_CODEC_NODATA_BITS: u32 = 0x7fc00000u;
const RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG: u32 = 0x10000u;
const RASTER_BLOCK_CODEC_REFINEMENT_SHIFT: u32 = 17u;

struct RasterBlockCodecSample {
  valueBits: u32,
  validity: u32,
}

fn rasterBlockCodecExponent(bits: u32) -> u32 {
  return (bits >> 23u) & 255u;
}

fn rasterBlockCodecSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, rasterBlockCodecExponent(bits) != 0u);
}

// Returns the truncated value and a sticky flag for any discarded fractional tail.
fn rasterBlockCodecAlign(value: u32, distance: u32) -> vec2<u32> {
  if (distance == 0u) { return vec2<u32>(value, 0u); }
  if (distance >= 32u) { return vec2<u32>(0u, u32(value != 0u)); }
  return vec2<u32>(value >> distance, u32((value << (32u - distance)) != 0u));
}

// One binary32 rounding of a weighted sum. The codec uses weights <= 7 with sum <= 8,
// or (1, 1) with divisor 1 for a difference. The 24-bit significands and five low
// guard bits fit in one u32 after weighting. Alignment is exact for exponent gaps <= 5.
// Beyond that, the smaller term is < 7 * 2 / 64 of the larger-exponent term. There is
// still at least one normalization bit on the right, so the rounding divisor is even.
// The discarded fraction is smaller than one unit of magnitude. Its direction matters
// at exact rounding thresholds, where it breaks ties or changes an upward rounding.
fn rasterBlockCodecBlend(
  first: u32, second: u32, firstWeight: u32, secondWeight: u32,
  divisor: u32, roundOutward: bool
) -> u32 {
  let firstExponent = max(rasterBlockCodecExponent(first), 1u);
  let secondExponent = max(rasterBlockCodecExponent(second), 1u);
  let commonExponent = max(firstExponent, secondExponent);
  let firstAlignment = rasterBlockCodecAlign(
    (rasterBlockCodecSignificand(first) * firstWeight) << 5u, commonExponent - firstExponent
  );
  let secondAlignment = rasterBlockCodecAlign(
    (rasterBlockCodecSignificand(second) * secondWeight) << 5u, commonExponent - secondExponent
  );
  let firstAligned = firstAlignment.x;
  let secondAligned = secondAlignment.x;
  let firstSign = first & RASTER_BLOCK_CODEC_SIGN_BIT;
  let secondSign = second & RASTER_BLOCK_CODEC_SIGN_BIT;
  var magnitude = firstAligned + secondAligned;
  var sign = firstSign;
  if (firstSign != secondSign) {
    if (firstAligned < secondAligned) {
      magnitude = secondAligned - firstAligned;
      sign = secondSign;
    } else {
      magnitude = firstAligned - secondAligned;
    }
  }
  if (magnitude == 0u) { return 0u; }

  // Find the leading bit of magnitude / divisor, even when that quotient is below one.
  var leading = i32(firstLeadingBit(magnitude)) - i32(firstLeadingBit(divisor));
  if (leading < 0i) {
    if ((magnitude << u32(-leading)) < divisor) { leading -= 1i; }
  } else if (magnitude < (divisor << u32(leading))) {
    leading -= 1i;
  }
  var exponent = max(1i, i32(commonExponent) + leading - 28i);
  let shift = exponent - i32(commonExponent) + 5i;
  let numerator = magnitude << u32(max(-shift, 0i));
  let denominator = divisor << u32(max(shift, 0i));
  var significand = numerator / denominator;
  let remainder = numerator % denominator;
  let twiceRemainder = remainder * 2u;
  let hasTail = (firstAlignment.y | secondAlignment.y) != 0u;
  let tailSign = select(secondSign, firstSign, firstAlignment.y != 0u);
  let tailIncreasesMagnitude = tailSign == sign;
  let roundTie = select((significand & 1u) != 0u, tailIncreasesMagnitude, hasTail);
  let roundNearest = twiceRemainder > denominator || (twiceRemainder == denominator && roundTie);
  let roundUp = remainder != 0u || (hasTail && tailIncreasesMagnitude);
  if (select(roundNearest, roundUp, roundOutward)) {
    significand += 1u;
  }
  if (significand >= 0x1000000u) {
    significand >>= 1u;
    exponent += 1i;
  }
  if (exponent > 254i) { return sign | RASTER_BLOCK_CODEC_MAXIMUM_FINITE; }
  if (significand == 0u) { return 0u; }
  if (significand < 0x800000u) { return sign | significand; }
  return sign | (u32(exponent) << 23u) | (significand & 0x7fffffu);
}

fn rasterBlockCodecEndpoints(minimum: u32, maximum: u32, refinement: u32) -> vec2<u32> {
  if (refinement == 1u) {
    let eighth = rasterBlockCodecBlend(minimum, maximum, 7u, 1u, 8u, false);
    return vec2<u32>(rasterBlockCodecBlend(minimum, eighth, 3u, 1u, 4u, false), maximum);
  }
  if (refinement == 2u) {
    let eighth = rasterBlockCodecBlend(minimum, maximum, 1u, 7u, 8u, false);
    return vec2<u32>(minimum, rasterBlockCodecBlend(eighth, maximum, 1u, 3u, 4u, false));
  }
  return vec2<u32>(minimum, maximum);
}

fn rasterBlockCodecLevel(endpoints: vec2<u32>, stepCount: u32, step: u32) -> u32 {
  return rasterBlockCodecBlend(endpoints.x, endpoints.y, stepCount - step, step, stepCount, false);
}

fn getRasterBlockCodecAddress(column: u32, row: u32, blockColumns: u32) -> vec2<u32> {
  return vec2<u32>((row / 4u) * blockColumns + column / 4u, (row % 4u) * 4u + column % 4u);
}

fn sampleRasterBlockCodec(blockWords: vec4<u32>, slot: u32) -> RasterBlockCodecSample {
  let bit = slot * 3u;
  var code: u32;
  if (bit < 32u) {
    code = blockWords.z >> bit;
    if (bit == 30u) { code = code | (blockWords.w << 2u); }
  } else {
    code = blockWords.w >> (bit - 32u);
  }
  code = code & 7u;
  let sixLevels = (blockWords.w & RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG) != 0u;
  let refinement = (blockWords.w >> RASTER_BLOCK_CODEC_REFINEMENT_SHIFT) & 3u;
  if (sixLevels && code == 7u) {
    return RasterBlockCodecSample(RASTER_BLOCK_CODEC_NODATA_BITS, 0u);
  }
  if (sixLevels && code == 6u) {
    return RasterBlockCodecSample(select(blockWords.x, blockWords.y, refinement == 2u), 1u);
  }

  let endpoints = rasterBlockCodecEndpoints(blockWords.x, blockWords.y, refinement);
  if (code == 0u) { return RasterBlockCodecSample(endpoints.x, 1u); }
  if (code == 1u) { return RasterBlockCodecSample(endpoints.y, 1u); }
  let stepCount = select(7u, 5u, sixLevels);
  return RasterBlockCodecSample(rasterBlockCodecLevel(endpoints, stepCount, code - 1u), 1u);
}
`;
