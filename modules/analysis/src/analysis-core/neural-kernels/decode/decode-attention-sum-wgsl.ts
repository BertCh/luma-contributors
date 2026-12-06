// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Use exact products for risky cancellation. Two float32 significands multiply
// to at most 48 bits. The lowest possible product bit is 2^-298, and the largest
// product is below 2^256, leaving more than 32 carry bits in the 640-bit sum.
export function getDecodeAttentionSumWGSL(
  queryWidth: number,
  minimumLanesPerKey: number,
  maximumLanesPerKey: number
) {
  const stepsAtWidth = (lanes: number) => Math.ceil(queryWidth / lanes) + Math.log2(lanes);
  // The maximum is at an endpoint: width / 2^p + p is convex in p. This bound
  // is shared by prefill and decode even when their tile widths differ.
  const roundingSteps =
    1 + Math.max(stepsAtWidth(minimumLanesPerKey), stepsAtWidth(maximumLanesPerKey));
  // A rounded product and its additions have error at most gamma(steps) times
  // their absolute magnitudes. Bound gamma by 2 * steps * 2^-24, and round
  // the number of terms and steps up to powers of two.
  const errorExponent =
    roundingSteps >= 2 ** 23
      ? 1024
      : Math.ceil(Math.log2(queryWidth)) + Math.ceil(Math.log2(roundingSteps)) - 23;
  return /* wgsl */ `
const DECODE_DOT_DIGITS: u32 = 80u;
const DECODE_DOT_EXPONENT_BIAS: i32 = 298;
const DECODE_DOT_PEAK_MASK: u32 = 0x3ffu;
const DECODE_DOT_POSITIVE: u32 = 0x400u;
const DECODE_DOT_NEGATIVE: u32 = 0x800u;
const DECODE_DOT_MIXED: u32 = 0xc00u; // Both product sign flags.
const DECODE_DOT_INVALID: u32 = 0xffffffffu;

fn mergeDecodeDotFlags(first: u32, second: u32) -> u32 {
  return ((first | second) & ~DECODE_DOT_PEAK_MASK) |
    max(first & DECODE_DOT_PEAK_MASK, second & DECODE_DOT_PEAK_MASK);
}

fn getDecodeProductFlags(product: PlanarDistanceValue) -> u32 {
  if (product.significand == 0.0) { return 0u; }
  return u32(product.exponent + DECODE_DOT_EXPONENT_BIAS) |
    select(DECODE_DOT_POSITIVE, DECODE_DOT_NEGATIVE, product.significand < 0.0);
}

fn sumCancelledDecodeDot(queryBase: u32, keyBase: u32) -> PlanarDistanceValue {
  var digits: array<i32, DECODE_DOT_DIGITS>;
  for (var channel = 0u; channel < ${queryWidth}u; channel++) {
    let queryBits = bitcast<u32>(query[queryOffset + queryBase + channel]);
    let keyBits = bitcast<u32>(key[keyOffset + keyBase + channel]);
    let queryExponent = (queryBits >> 23u) & 255u;
    let keyExponent = (keyBits >> 23u) & 255u;
    let queryMantissa = (queryBits & 0x7fffffu) | select(0u, 0x800000u, queryExponent != 0u);
    let keyMantissa = (keyBits & 0x7fffffu) | select(0u, 0x800000u, keyExponent != 0u);
    if (queryMantissa != 0u && keyMantissa != 0u) {
      let queryLow = queryMantissa & 0xfffu;
      let keyLow = keyMantissa & 0xfffu;
      let queryHigh = queryMantissa >> 12u;
      let keyHigh = keyMantissa >> 12u;
      // Form the exact 48-bit product as two 24-bit words from four u32 products.
      let middle = queryLow * keyHigh + queryHigh * keyLow;
      let lower = queryLow * keyLow + ((middle & 0xfffu) << 12u);
      let upper = queryHigh * keyHigh + (middle >> 12u) + (lower >> 24u);
      let bitOffset = max(1u, queryExponent) + max(1u, keyExponent) - 2u;
      let digit = bitOffset >> 3u;
      let shift = bitOffset & 7u;
      let lowWord = (lower & 0xffffffu) << shift;
      let highWord = (upper << shift) | (lowWord >> 24u);
      let polarity = select(1, -1, ((queryBits ^ keyBits) >> 31u) != 0u);
      for (var byte = 0u; byte < 3u; byte++) {
        digits[digit + byte] += polarity * i32((lowWord >> (8u * byte)) & 255u);
      }
      for (var byte = 0u; byte < 4u; byte++) {
        digits[digit + 3u + byte] += polarity * i32((highWord >> (8u * byte)) & 255u);
      }
    }
    // Bound each signed digit before another block can add up to 65536 * 255.
    if ((channel & 0xffffu) == 0xffffu) {
      for (var digit = 0u; digit + 1u < DECODE_DOT_DIGITS; digit++) {
        let carry = digits[digit] >> 8u;
        digits[digit] &= 255;
        digits[digit + 1u] += carry;
      }
    }
  }
  for (var digit = 0u; digit + 1u < DECODE_DOT_DIGITS; digit++) {
    let carry = digits[digit] >> 8u;
    digits[digit] &= 255;
    digits[digit + 1u] += carry;
  }
  let negative = digits[DECODE_DOT_DIGITS - 1u] < 0;
  if (negative) {
    var carry = 1;
    for (var digit = 0u; digit < DECODE_DOT_DIGITS; digit++) {
      let magnitudeDigit = 255 - (digits[digit] & 255) + carry;
      digits[digit] = magnitudeDigit & 255;
      carry = magnitudeDigit >> 8u;
    }
  }
  var high = DECODE_DOT_DIGITS * 8u - 1u;
  while (high > 0u && (u32(digits[high >> 3u]) & (1u << (high & 7u))) == 0u) {
    high--;
  }
  let cut = max(23u, high) - 23u;
  var significand = 0u;
  for (var bit = cut; bit <= high; bit++) {
    significand |= ((u32(digits[bit >> 3u]) >> (bit & 7u)) & 1u) << (bit - cut);
  }
  if (cut > 0u) {
    let guard = cut - 1u;
    let digit = guard >> 3u;
    let mask = 1u << (guard & 7u);
    if ((u32(digits[digit]) & mask) != 0u) {
      var roundUp = (significand & 1u) != 0u || (u32(digits[digit]) & (mask - 1u)) != 0u;
      for (var lower = 0u; lower < digit && !roundUp; lower++) {
        roundUp = digits[lower] != 0;
      }
      significand += u32(roundUp);
    }
  }
  return getPlanarDistanceValue(
    select(f32(significand), -f32(significand), negative), i32(cut) - 298);
}

fn recoverDecodeDot(dotValue: PlanarDistanceValue, flags: u32, scale: f32, queryBase: u32, keyBase: u32) -> PlanarDistanceValue {
  if ((flags & DECODE_DOT_MIXED) == DECODE_DOT_MIXED) {
    let peakExponent = i32(flags & DECODE_DOT_PEAK_MASK) - DECODE_DOT_EXPONENT_BIAS;
    let scaledErrorExponent = peakExponent + getPlanarDistanceValue(scale, 0).exponent + ${errorExponent};
    // Keep the fast tree for well-conditioned dots whose scaled error bound
    // is below 1/1024. Strong cancellation can matter even at small scale.
    if (scaledErrorExponent >= -10 || dotValue.significand == 0.0 ||
        dotValue.exponent <= peakExponent - 22) {
      return sumCancelledDecodeDot(queryBase, keyBase);
    }
  }
  return PlanarDistanceValue(dotValue.significand, dotValue.exponent);
}
`;
}
