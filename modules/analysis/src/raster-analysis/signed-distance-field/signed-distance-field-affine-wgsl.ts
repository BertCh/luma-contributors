// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Packed affine validation and cancellation-safe sampling. Requires EXACT_ORIENTATION_WGSL. @internal */
export const SIGNED_DISTANCE_RASTER_WGSL = /* wgsl */ `
override WIDTH: u32;
override PIXEL_SHIFT: f32;

struct AffineProduct {
  words: vec2u,
  exponent: i32,
  negative: bool,
}

fn makeAffineProduct(first: u32, second: u32) -> AffineProduct {
  if ((first & 0x7fffffffu) == 0u || (second & 0x7fffffffu) == 0u) {
    return AffineProduct(vec2u(0u), 0, false);
  }
  let words = multiply24((first & 0x7fffffu) | 0x800000u, (second & 0x7fffffu) | 0x800000u);
  let exponent = i32((first >> 23u) & 255u) + i32((second >> 23u) & 255u) - 300;
  return AffineProduct(words, exponent, ((first ^ second) >> 31u) != 0u);
}

fn isNormalOrZero(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}

fn hasInvertiblePackedAxes() -> bool {
  let columnX = parameters[parametersOffset + 2u];
  let rowX = parameters[parametersOffset + 3u];
  let columnY = parameters[parametersOffset + 4u];
  let rowY = parameters[parametersOffset + 5u];
  if (!(isNormalOrZero(columnX) && isNormalOrZero(rowX) &&
        isNormalOrZero(columnY) && isNormalOrZero(rowY))) { return false; }
  let left = makeAffineProduct(columnX, rowY);
  let right = makeAffineProduct(columnY, rowX);
  if (left.words.y == 0u || right.words.y == 0u) {
    return left.words.y != right.words.y;
  }
  if (left.negative != right.negative) { return true; }
  // Both products have 47 or 48 significant bits, so equality can span at most one exponent.
  let difference = left.exponent - right.exponent;
  if (difference == 0) { return any(left.words != right.words); }
  if (abs(difference) > 1) { return true; }
  let larger = select(right.words, left.words, difference > 0);
  let smaller = select(left.words, right.words, difference > 0);
  let doubled = vec2u(larger.x << 1u, (larger.y << 1u) | (larger.x >> 31u));
  return any(doubled != smaller);
}

fn getExactAffineAxis(terms: array<AffineProduct, 3>) -> u32 {
  var minimumExponent = 1000;
  var maximumExponent = -1000;
  for (var termIndex = 0u; termIndex < 3u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y != 0u) {
      minimumExponent = min(minimumExponent, term.exponent);
      maximumExponent = max(maximumExponent, term.exponent);
    }
  }
  if (minimumExponent > maximumExponent) { return 0u; }
  // Three 48-bit products shifted by at most 200 bits fit the shared 256-bit accumulator.
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return 0x7fc00000u; }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var termIndex = 0u; termIndex < 3u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y == 0u) { continue; }
    let shift = u32(term.exponent - minimumExponent);
    if (term.negative) {
      accumulateShifted(&negative, term.words.x, term.words.y, shift);
    } else {
      accumulateShifted(&positive, term.words.x, term.words.y, shift);
    }
  }
  var negativeSum = false;
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) {
      negativeSum = plus < minus;
      break;
    }
  }
  var borrow = 0u;
  var highWord = 0u;
  var precedingWord = 0u;
  var wordBelowHigh = 0u;
  var highSlot = 0u;
  var lowBit = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let larger = select(positive[slot], negative[slot], negativeSum);
    let smaller = select(negative[slot], positive[slot], negativeSum);
    let difference = larger - smaller - borrow;
    borrow = select(0u, 1u, larger < smaller || (larger == smaller && borrow != 0u));
    if (difference != 0u) {
      if (highWord == 0u) { lowBit = slot * 32u + countTrailingZeros(difference); }
      highWord = difference;
      wordBelowHigh = precedingWord;
      highSlot = slot;
    }
    precedingWord = difference;
  }
  if (highWord == 0u) { return 0u; }
  let highBit = 31u - countLeadingZeros(highWord);
  let absoluteHighBit = highSlot * 32u + highBit;
  let exponent = minimumExponent + i32(absoluteHighBit);
  if (exponent < -126 || exponent > 127) { return 0x7fc00000u; }
  var significand = 0u;
  if (highBit >= 23u) {
    significand = highWord >> (highBit - 23u);
  } else {
    significand = (highWord << (23u - highBit)) | (wordBelowHigh >> (9u + highBit));
  }
  var rounded = (u32(exponent + 127) << 23u) | (significand & 0x7fffffu);
  if (absoluteHighBit >= 24u) {
    var roundingBit = 0u;
    if (highBit >= 24u) {
      roundingBit = (highWord >> (highBit - 24u)) & 1u;
    } else {
      roundingBit = (wordBelowHigh >> (highBit + 8u)) & 1u;
    }
    if (roundingBit != 0u &&
        (lowBit < absoluteHighBit - 24u || (significand & 1u) != 0u)) { rounded++; }
  }
  return rounded | select(0u, 0x80000000u, negativeSum);
}

fn getAffineAxisBits(axis: u32, pixel: vec2f) -> u32 {
  let origin = parameters[parametersOffset + axis];
  let column = parameters[parametersOffset + 2u + 2u * axis];
  let row = parameters[parametersOffset + 3u + 2u * axis];
  if (!(isNormalOrZero(origin) && isNormalOrZero(column) && isNormalOrZero(row))) {
    return 0x7fc00000u;
  }
  let columnPixel = bitcast<u32>(pixel.x);
  let rowPixel = bitcast<u32>(pixel.y);
  let columnActive = (column & 0x7fffffffu) != 0u && columnPixel != 0u;
  let rowActive = (row & 0x7fffffffu) != 0u && rowPixel != 0u;
  if (!columnActive && !rowActive) { return origin; }
  if ((origin & 0x7fffffffu) == 0u && columnActive != rowActive) {
    let coefficient = select(row, column, columnActive);
    let pixelValue = select(pixel.y, pixel.x, columnActive);
    // Pixel values are in [0.5, 2^22]. Keep the product normal and finite.
    let exponent = (coefficient >> 23u) & 255u;
    if (exponent >= 2u && exponent <= 230u) {
      return bitcast<u32>(bitcast<f32>(coefficient) * pixelValue);
    }
  }
  return getExactAffineAxis(array<AffineProduct, 3>(
    makeAffineProduct(origin, 0x3f800000u),
    makeAffineProduct(column, columnPixel),
    makeAffineProduct(row, rowPixel)
  ));
}

fn getSamplePositionBits(column: u32, row: u32) -> vec2u {
  let pixel = vec2f(f32(column), f32(row)) + vec2f(PIXEL_SHIFT);
  return vec2u(getAffineAxisBits(0u, pixel), getAffineAxisBits(1u, pixel));
}`;
