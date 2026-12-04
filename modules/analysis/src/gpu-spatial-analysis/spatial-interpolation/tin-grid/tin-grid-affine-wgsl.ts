// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact edge sign and float32 area for an affine center between float32 coordinates. @internal */
export const TIN_GRID_AFFINE_EDGE_WGSL = /* wgsl */ `
// Fourteen terms of up to 72 bits, shifted by up to 180 bits, fit in 256 bits.
const AFFINE_EDGE_MAXIMUM_SPAN: i32 = 180;
const AFFINE_EDGE_SIGN_BIT: u32 = 0x80000000u;
const AFFINE_EDGE_ONE: u32 = 0x3f800000u;

struct AffineEdgeArea { orientation: i32, magnitude: f32 }

// Multiply a 48-bit product by a 24-bit significand. The two partial products start
// 24 bits apart. Accumulating separately incorporates both carries into the same sum.
fn accumulateAffineEdgeTerm(
  accumulator: ptr<function, array<u32, 8>>,
  product: vec2u,
  factorBits: u32,
  shift: u32
) {
  if (factorBits == AFFINE_EDGE_ONE) {
    accumulateShifted(accumulator, product.x, product.y, shift + 23u);
    return;
  }
  let factor = (factorBits & 0x7fffffu) | 0x800000u;
  let lower = multiply24(product.x & 0xffffffu, factor);
  let upper = multiply24((product.x >> 24u) | (product.y << 8u), factor);
  accumulateShifted(accumulator, lower.x, lower.y, shift);
  accumulateShifted(accumulator, upper.x, upper.y, shift + 24u);
}

// Evaluate orient(start, end, P), where P = origin + pixel.x * column + pixel.y * row.
// Expand as cross(start, end) + cross(end - start, P). No vertex difference or
// affine sum is rounded before applying the edge predicate.
fn getAffineEdgeArea(start: vec2f, end: vec2f, pixel: vec2f) -> AffineEdgeArea {
  let startBits = bitcast<vec2u>(start);
  let endBits = bitcast<vec2u>(end);
  let originX = parameters[parametersOffset];
  let originY = parameters[parametersOffset + 1u];
  let columnX = parameters[parametersOffset + 2u];
  let rowX = parameters[parametersOffset + 3u];
  let columnY = parameters[parametersOffset + 4u];
  let rowY = parameters[parametersOffset + 5u];
  let products = array<AffineProduct, 14>(
    makeAffineProduct(startBits.x, endBits.y),
    makeAffineProduct(startBits.y ^ AFFINE_EDGE_SIGN_BIT, endBits.x),
    makeAffineProduct(endBits.x, originY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, originY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, originX),
    makeAffineProduct(startBits.y, originX),
    makeAffineProduct(endBits.x, columnY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, columnY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, columnX),
    makeAffineProduct(startBits.y, columnX),
    makeAffineProduct(endBits.x, rowY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, rowY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, rowX),
    makeAffineProduct(startBits.y, rowX)
  );
  let factors = array<u32, 3>(AFFINE_EDGE_ONE, bitcast<u32>(pixel.x), bitcast<u32>(pixel.y));
  var minimumExponent = 1000;
  var maximumExponent = -1000;
  for (var termIndex = 0u; termIndex < 14u; termIndex++) {
    let product = products[termIndex];
    // Six constant terms, then four terms per pixel axis.
    let factor = factors[(max(termIndex, 2u) - 2u) / 4u];
    if (product.words.y == 0u || factor == 0u) { continue; }
    let exponent = product.exponent + i32(factor >> 23u) - 150;
    minimumExponent = min(minimumExponent, exponent);
    maximumExponent = max(maximumExponent, exponent);
  }
  if (minimumExponent > maximumExponent) { return AffineEdgeArea(0, 0.0); }
  if (maximumExponent - minimumExponent > AFFINE_EDGE_MAXIMUM_SPAN) {
    return AffineEdgeArea(2, 0.0);
  }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var termIndex = 0u; termIndex < 14u; termIndex++) {
    let product = products[termIndex];
    let factor = factors[(max(termIndex, 2u) - 2u) / 4u];
    if (product.words.y == 0u || factor == 0u) { continue; }
    let shift = u32(product.exponent + i32(factor >> 23u) - 150 - minimumExponent);
    if (product.negative) {
      accumulateAffineEdgeTerm(&negative, product.words, factor, shift);
    } else {
      accumulateAffineEdgeTerm(&positive, product.words, factor, shift);
    }
  }
  var orientation = 0;
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) {
      orientation = select(-1, 1, plus > minus);
      break;
    }
  }
  if (orientation <= 0) { return AffineEdgeArea(orientation, 0.0); }

  // Positive determinant. Subtract in word order and retain its top two words to
  // truncate the magnitude to 24 bits, following orientExactDeterminant's convention.
  var borrow = 0u;
  var highestWord = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  var highestSlot = 0u;
  var lowestBit = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let plus = positive[slot];
    let minus = negative[slot];
    let difference = plus - minus - borrow;
    borrow = select(0u, 1u, plus < minus || (plus == minus && borrow != 0u));
    if (difference != 0u) {
      if (highestWord == 0u) { lowestBit = slot * 32u + countTrailingZeros(difference); }
      highestWord = difference;
      lowerWord = precedingWord;
      highestSlot = slot;
    }
    precedingWord = difference;
  }
  if (highestWord == 0u) { return AffineEdgeArea(2, 0.0); }
  let highestBit = 31u - countLeadingZeros(highestWord);
  let leadingBit = highestSlot * 32u + highestBit;
  let exponent = minimumExponent + i32(leadingBit);
  if (exponent < -126 || exponent > 127) { return AffineEdgeArea(2, 0.0); }
  var significand = 0u;
  if (highestBit >= 23u) {
    significand = highestWord >> (highestBit - 23u);
  } else {
    significand = (highestWord << (23u - highestBit)) | (lowerWord >> (9u + highestBit));
  }
  if (exponent == 127 && significand == 0xffffffu && leadingBit > 23u &&
      lowestBit < leadingBit - 23u) {
    return AffineEdgeArea(2, 0.0);
  }
  let word = (u32(exponent + 127) << 23u) | (significand & 0x7fffffu);
  return AffineEdgeArea(1, bitcast<f32>(word));
}`;
