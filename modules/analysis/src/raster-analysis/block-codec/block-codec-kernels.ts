// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_BLOCK_CODEC_SAMPLE_WGSL} from './block-codec-sample-wgsl';

const ENCODE_DECLARATIONS = /* wgsl */ `
struct RasterBlockCodecDistance {
  lower: u32,
  upper: u32,
  ceiling: u32,
}

struct RasterBlockCodecCandidate {
  packed: vec2<u32>,
  maximumDistance: RasterBlockCodecDistance,
}

fn rasterBlockCodecOrder(bits: u32) -> u32 {
  return select(bits ^ RASTER_BLOCK_CODEC_SIGN_BIT, ~bits, (bits & RASTER_BLOCK_CODEC_SIGN_BIT) != 0u);
}

fn getRasterBlockCodecDistance(value: u32, level: u32) -> RasterBlockCodecDistance {
  if (value == level) { return RasterBlockCodecDistance(0u, 0u, 0u); }
  let ascending = rasterBlockCodecOrder(value) < rasterBlockCodecOrder(level);
  let lower = select(level, value, ascending);
  let upper = select(value, level, ascending);
  let ceiling = rasterBlockCodecBlend(upper, lower ^ RASTER_BLOCK_CODEC_SIGN_BIT, 1u, 1u, 1u, true);
  return RasterBlockCodecDistance(lower, upper, ceiling);
}

// Signed digit of an exact binary32 value in units of 2^-149. Each 24-bit significand
// occupies at most two base-2^28 digits. Four signed digits and a carry fit in i32.
fn rasterBlockCodecDistanceDigit(bits: u32, digitOffset: i32) -> i32 {
  let shift = i32(max(1u, rasterBlockCodecExponent(bits))) - 1i - digitOffset;
  if (shift <= -24i || shift >= 28i) { return 0i; }
  let significand = rasterBlockCodecSignificand(bits);
  let digit = i32(((significand << u32(max(shift, 0i))) >> u32(max(-shift, 0i))) & 0xfffffffu);
  return select(digit, -digit, (bits & RASTER_BLOCK_CODEC_SIGN_BIT) != 0u);
}

fn rasterBlockCodecDistanceLess(first: RasterBlockCodecDistance, second: RasterBlockCodecDistance) -> bool {
  if (first.ceiling != second.ceiling) { return first.ceiling < second.ceiling; }
  if (first.lower == second.lower) {
    return rasterBlockCodecOrder(first.upper) < rasterBlockCodecOrder(second.upper);
  }
  if (first.upper == second.upper) {
    return rasterBlockCodecOrder(second.lower) < rasterBlockCodecOrder(first.lower);
  }

  // On a rounded tie, the final carry is the exact sign of
  // (first.upper - first.lower) - (second.upper - second.lower).
  // Ten base-2^28 digits cover all 277 magnitude bits of a finite binary32 value
  // and the extra carry bits for the four terms.
  var carry = 0i;
  for (var digitOffset = 0i; digitOffset < 280i; digitOffset += 28i) {
    let digit = carry +
      rasterBlockCodecDistanceDigit(first.upper, digitOffset) -
      rasterBlockCodecDistanceDigit(first.lower, digitOffset) -
      rasterBlockCodecDistanceDigit(second.upper, digitOffset) +
      rasterBlockCodecDistanceDigit(second.lower, digitOffset);
    carry = digit >> 28u;
  }
  return carry < 0i;
}

fn fitRasterBlockCodecCandidate(
  tile: array<u32, 16>, minimum: u32, maximum: u32, sixLevels: bool, refinement: u32
) -> RasterBlockCodecCandidate {
  let endpoints = rasterBlockCodecEndpoints(minimum, maximum, refinement);
  let stepCount = select(7u, 5u, sixLevels);
  let palette = array<u32, 8>(
    endpoints.x, endpoints.y,
    rasterBlockCodecLevel(endpoints, stepCount, 1u),
    rasterBlockCodecLevel(endpoints, stepCount, 2u),
    rasterBlockCodecLevel(endpoints, stepCount, 3u),
    rasterBlockCodecLevel(endpoints, stepCount, 4u),
    select(
      rasterBlockCodecLevel(endpoints, 7u, 5u), select(minimum, maximum, refinement == 2u),
      sixLevels
    ),
    rasterBlockCodecLevel(endpoints, 7u, 6u)
  );
  var packed = vec2<u32>(0u);
  var maximumDistance = RasterBlockCodecDistance(0u, 0u, 0u);
  for (var slot = 0u; slot < 16u; slot++) {
    let value = tile[slot];
    var code = 7u;
    if (value != RASTER_BLOCK_CODEC_NODATA_BITS) {
      code = 0u;
      var distance = getRasterBlockCodecDistance(value, palette[0u]);
      let levelCount = select(8u, 7u, sixLevels);
      for (var levelIndex = 1u; levelIndex < levelCount; levelIndex++) {
        let candidateDistance = getRasterBlockCodecDistance(value, palette[levelIndex]);
        if (rasterBlockCodecDistanceLess(candidateDistance, distance)) {
          code = levelIndex;
          distance = candidateDistance;
        }
      }
      if (rasterBlockCodecDistanceLess(maximumDistance, distance)) { maximumDistance = distance; }
    } else if (!sixLevels) {
      // Padding on an otherwise valid edge block has canonical code zero.
      code = 0u;
    }
    let bit = slot * 3u;
    if (bit < 32u) {
      packed.x = packed.x | (code << bit);
      if (bit == 30u) { packed.y = packed.y | (code >> 2u); }
    } else {
      packed.y = packed.y | (code << (bit - 32u));
    }
  }
  return RasterBlockCodecCandidate(packed, maximumDistance);
}
`;

export function getRasterBlockCodecEncodeWGSL(
  hasValidity: boolean,
  hasApproximation: boolean,
  hasParameters: boolean
) {
  return {
    declarations: /* wgsl */ `
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override BLOCK_COLUMNS: u32;
${RASTER_BLOCK_CODEC_SAMPLE_WGSL}
${ENCODE_DECLARATIONS}`,
    body: /* wgsl */ `
let nodataBits = ${hasParameters ? 'parameters[parametersOffset]' : 'RASTER_BLOCK_CODEC_NODATA_BITS'};
let blockColumn = index % BLOCK_COLUMNS;
let blockRow = index / BLOCK_COLUMNS;
var minimum = 0u;
var maximum = 0u;
var hasValue = false;
var sixLevels = false;
var tile: array<u32, 16>;
for (var slot = 0u; slot < 16u; slot++) {
  let column = 4u * blockColumn + slot % 4u;
  let row = 4u * blockRow + slot / 4u;
  var value = RASTER_BLOCK_CODEC_NODATA_BITS;
  if (column < RASTER_WIDTH && row < RASTER_HEIGHT) {
    let cell = row * RASTER_WIDTH + column;
    let raw = inputValues[inputValuesOffset + cell];
    let bits = select(raw, 0u, (raw & RASTER_BLOCK_CODEC_MAGNITUDE_MASK) == 0u);
    let valid = bits != nodataBits &&
      (bits & RASTER_BLOCK_CODEC_MAGNITUDE_MASK) < RASTER_BLOCK_CODEC_FINITE_LIMIT
      ${hasValidity ? '&& inputValidity[inputValidityOffset + cell] != 0u' : ''};
    if (valid) {
      value = bits;
      if (!hasValue || rasterBlockCodecOrder(value) < rasterBlockCodecOrder(minimum)) {
        minimum = value;
      }
      if (!hasValue || rasterBlockCodecOrder(value) > rasterBlockCodecOrder(maximum)) {
        maximum = value;
      }
      hasValue = true;
    } else {
      sixLevels = true;
    }
  }
  tile[slot] = value;
}

var best = fitRasterBlockCodecCandidate(tile, minimum, maximum, sixLevels, 0u);
var bestRefinement = 0u;
if (minimum != maximum && best.maximumDistance.ceiling != 0u) {
  for (var refinement = 1u; refinement <= 2u; refinement++) {
    let candidate = fitRasterBlockCodecCandidate(tile, minimum, maximum, sixLevels, refinement);
    if (rasterBlockCodecDistanceLess(candidate.maximumDistance, best.maximumDistance)) {
      best = candidate;
      bestRefinement = refinement;
    }
  }
}
let base = compressedOffset + index * 4u;
compressed[base] = minimum;
compressed[base + 1u] = maximum;
compressed[base + 2u] = best.packed.x;
compressed[base + 3u] = best.packed.y |
  select(0u, RASTER_BLOCK_CODEC_SIX_LEVEL_FLAG, sixLevels) |
  (bestRefinement << RASTER_BLOCK_CODEC_REFINEMENT_SHIFT);
maximumError[maximumErrorOffset + index] = best.maximumDistance.ceiling;
${hasApproximation ? 'if (index == 0u) { approximation[approximationOffset] = 1u; }' : ''}
`
  };
}

export const RASTER_BLOCK_CODEC_DECODE_WGSL = {
  declarations: /* wgsl */ `
override RASTER_WIDTH: u32;
override BLOCK_COLUMNS: u32;
${RASTER_BLOCK_CODEC_SAMPLE_WGSL}`,
  body: /* wgsl */ `
let address = getRasterBlockCodecAddress(index % RASTER_WIDTH, index / RASTER_WIDTH, BLOCK_COLUMNS);
let base = compressedOffset + 4u * address.x;
let blockWords = vec4<u32>(
  compressed[base], compressed[base + 1u], compressed[base + 2u], compressed[base + 3u]
);
let sample = sampleRasterBlockCodec(blockWords, address.y);
outputValues[outputValuesOffset + index] = sample.valueBits;
outputValidity[outputValidityOffset + index] = sample.validity;`
};
