// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * The published FFT uses at most 22 butterfly stages. A stage can increase a single real or
 * imaginary component by less than eightfold, including twiddle and arithmetic rounding.
 * An input below 2^49 thus keeps even that conservative intermediate bound below 2^115.
 */
export const SPECTRAL_POISSON_FFT_INPUT_EXPONENT = 48;

/**
 * The signed exact sum needs fewer than 300 bits in units of 2^-149 for up to 2^22 f32 cells.
 * Each base-256 bin has magnitude at most 255 * 2^22, including any atomic prefix, so
 * both signs and the subsequent carry fit in i32. Each cell contributes to at most four bins.
 */
export const SPECTRAL_POISSON_MEAN_BIN_COUNT = 38;

/** Keeps signed response exponents, including subnormal FFT bins, positive for atomicMax. */
export const SPECTRAL_POISSON_RESPONSE_EXPONENT_BIAS = 512;

/**
 * Keep the significand normal during calibration, spectral division and reconstruction.
 * Carry the power of two as an integer until a checked storage conversion. This prevents
 * overflow and lets us recognize subnormal storage words without float comparison or arithmetic.
 */
export const SPECTRAL_POISSON_ARITHMETIC_WGSL = /* wgsl */ `
struct SpectralValue { significand: f32, exponent: i32 }
const SIGN_MASK: u32 = 0x80000000u;
const FRACTION_MASK: u32 = 0x007fffffu;
const UNIT_WORD: u32 = 0x3f800000u;
const OVERFLOW_WORD: u32 = 0x7f800000u;
const MISSING_WORD: u32 = 0x7fc00000u;

fn exponentBits(word: u32) -> u32 {
  return (word >> 23u) & 255u;
}

fn meanCarry(value: i32) -> i32 {
  // Strip the nonnegative low digit before signed division, including for negative totals.
  return (value - i32(bitcast<u32>(value) & 255u)) / 256;
}

fn unpackSpectralValue(word: u32) -> SpectralValue {
  let exponent = exponentBits(word);
  let fraction = word & FRACTION_MASK;
  let sign = word & SIGN_MASK;
  if (exponent != 0u) {
    return SpectralValue(bitcast<f32>(sign | UNIT_WORD | fraction), i32(exponent) - 127);
  }
  if (fraction == 0u) {
    return SpectralValue(0.0, 0);
  }
  let highestBit = firstLeadingBit(fraction);
  let normalized = (fraction << (23u - highestBit)) & FRACTION_MASK;
  return SpectralValue(bitcast<f32>(sign | UNIT_WORD | normalized), i32(highestBit) - 149);
}

fn normalizeSpectralValue(significand: f32, exponent: i32) -> SpectralValue {
  var value = unpackSpectralValue(bitcast<u32>(significand));
  value.exponent += exponent;
  return value;
}

fn divideSpectralValues(numerator: SpectralValue, denominator: SpectralValue) -> SpectralValue {
  return normalizeSpectralValue(
    numerator.significand / denominator.significand, numerator.exponent - denominator.exponent
  );
}

fn addSpectralValues(left: SpectralValue, right: SpectralValue) -> SpectralValue {
  if (left.significand == 0.0) { return right; }
  if (right.significand == 0.0) { return left; }
  var larger = left;
  var smaller = right;
  if (right.exponent > left.exponent) {
    larger = right;
    smaller = left;
  }
  let difference = larger.exponent - smaller.exponent;
  // Beyond this separation the smaller addend is below half an ulp in either direction.
  if (difference > 25) { return larger; }
  let weight = bitcast<f32>(u32(127 - difference) << 23u);
  return normalizeSpectralValue(larger.significand + weight * smaller.significand, larger.exponent);
}

fn orderedSpectralWord(word: u32) -> u32 {
  return select(word ^ SIGN_MASK, ~word, (word & SIGN_MASK) != 0u);
}

fn spectralPackingOffset(minimumKey: u32, maximumKey: u32) -> SpectralValue {
  // For one-sign values within a factor of two, subtract the endpoint nearest zero exactly
  // (Sterbenz's lemma). Keeping the original values in wider ranges preserves small samples.
  if (minimumKey > maximumKey || ((minimumKey ^ maximumKey) & SIGN_MASK) != 0u) {
    return SpectralValue(0.0, 0);
  }
  let negative = (maximumKey & SIGN_MASK) == 0u;
  let minimumWord = select(minimumKey ^ SIGN_MASK, ~maximumKey, negative);
  if (maximumKey - minimumKey > (1u << 23u)) { return SpectralValue(0.0, 0); }
  // Return the negated endpoint for addition in extended-exponent arithmetic.
  return unpackSpectralValue(minimumWord ^ SIGN_MASK);
}

fn encodeSpectralValue(value: SpectralValue) -> u32 {
  if (value.significand == 0.0) { return 0u; }
  // Return an integer sentinel before constructing an out-of-range float.
  if (value.exponent > 127) { return OVERFLOW_WORD; }
  let word = bitcast<u32>(value.significand);
  let sign = word & SIGN_MASK;
  let fraction = word & FRACTION_MASK;
  if (value.exponent >= -126) {
    return sign | (u32(value.exponent + 127) << 23u) | fraction;
  }
  if (value.exponent < -150) { return sign; }
  // Round subnormal output words to nearest, ties to even, using integer operations.
  let significand = (1u << 23u) | fraction;
  let shift = u32(-126 - value.exponent);
  let truncated = significand >> shift;
  let rounded = (significand + (1u << (shift - 1u)) - 1u + (truncated & 1u)) >> shift;
  return sign | rounded;
}

fn roundMeanWindow(bitWindow: u32, hasStickyBits: bool, bitShift: u32) -> u32 {
  if (bitShift > 32u) { return 0u; }
  let half = 1u << (bitShift - 1u);
  let lower = bitWindow & (half | (half - 1u));
  // Two shifts also handle a 32-bit truncation without wrapping the WGSL shift count.
  let truncated = (bitWindow >> (bitShift - 1u)) >> 1u;
  return truncated + u32(lower > half || (lower == half && (hasStickyBits || (truncated & 1u) != 0u)));
}
`;

/** Round the exact signed bins to extended-exponent and binary32 representations independently. */
export function getSpectralPoissonMeanWGSL(cellCount: number): string {
  return /* wgsl */ `
var carry: i32 = 0i;
for (var digit = 0u; digit < ${SPECTRAL_POISSON_MEAN_BIN_COUNT}u; digit++) {
  carry = meanCarry(bins[binsOffset + digit] + carry);
}
let negative = (bitcast<u32>(carry) & SIGN_MASK) != 0u;
let sign = select(1i, -1i, negative);
carry = 0i;
var window = 0u;
var sticky = false;
var highestWindow = 0u;
var highestSticky = false;
var highestDigit = 0u;
for (var digit = 0u; digit < ${SPECTRAL_POISSON_MEAN_BIN_COUNT}u; digit++) {
  let digitAndCarry = sign * bins[binsOffset + digit] + carry;
  carry = meanCarry(digitAndCarry);
  let digitValue = bitcast<u32>(digitAndCarry) & 255u;
  sticky = sticky || (window & 255u) != 0u;
  window = (window >> 8u) | (digitValue << 24u);
  if (digitValue != 0u) {
    highestWindow = window;
    highestSticky = sticky;
    highestDigit = digit;
  }
}
mean[meanOffset] = 0u;
mean[meanOffset + 1u] = 0u;
mean[meanOffset + 2u] = 0u;
if (highestWindow != 0u) {
  let highestBit = firstLeadingBit(highestWindow);
  let shift = highestBit - 23u;
  let rounded = roundMeanWindow(highestWindow, highestSticky, shift);
  let exponent = i32(highestDigit) * 8 + i32(highestBit) - 24 - 149 - ${Math.log2(cellCount)};
  let signWord = select(0u, SIGN_MASK, negative);
  let significandWord = signWord | UNIT_WORD | (rounded & FRACTION_MASK);
  let roundedExponent = exponent + i32(rounded == (1u << 24u));
  mean[meanOffset] = significandWord;
  mean[meanOffset + 1u] = bitcast<u32>(roundedExponent);
  if (exponent >= -126) {
    mean[meanOffset + 2u] = encodeSpectralValue(SpectralValue(bitcast<f32>(significandWord), roundedExponent));
  } else {
    // Include every discarded bit before rounding to the fixed subnormal precision of 2^-149.
    let diagnosticShift = shift + u32(-126 - exponent);
    mean[meanOffset + 2u] = signWord | roundMeanWindow(highestWindow, highestSticky, diagnosticShift);
  }
}
`;
}
