// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Ordered numerator for weighted splat colors and attributes. Extreme components round
 * products across the composite walk's storage-backed boundary.
 * @internal
 */
export const SPLAT_WEIGHTED_SUM_WGSL = /* wgsl */ `
struct SplatWeightedAccumulator {
  sum: vec2f,
  scaled: bool,
  minimum: f32,
  maximum: f32,
  correctionResidual: f32,
  extreme: bool,
}

// The raster's original regular path covered this source magnitude. Even 2^16
// terms at the threshold reach at most 2^127 with weights bounded by one.
const SPLAT_WEIGHTED_ORDINARY_MAXIMUM = 0x1p111f;

fn createSplatWeightedAccumulator() -> SplatWeightedAccumulator {
  return SplatWeightedAccumulator(
    vec2f(0.0), false, 0x1.fffffep127f, -0x1.fffffep127f, 0.0, false);
}

fn wouldSplatWeightedSumOverflow(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let larger = max(firstMagnitude, secondMagnitude);
  if (larger < 0x7f000000u || ((firstWord ^ secondWord) & 0x80000000u) != 0u) {
    return false;
  }
  // The top float32 binade starts at 2^127 and its words are 2^104 apart.
  // A same-sign addition rounds to overflow half a step above the final finite word.
  let headroom: f32 = (f32(0x7f7fffffu - larger) + 0.5) * 0x1p104f;
  return bitcast<f32>(min(firstMagnitude, secondMagnitude)) >= headroom;
}

fn scaleSplatWeightedValue(value: f32) -> f32 {
  // Reserve a bit of headroom beyond the 2^16 tile limit for accumulated rounding.
  // Rebase normal results in integer space to keep the scale on the weighted product.
  let word = bitcast<u32>(value);
  if ((word & 0x7f800000u) >= (18u << 23u)) {
    return bitcast<f32>(word - (17u << 23u));
  }
  return value * 0x1p-17f;
}

fn addSplatWeightedValue(
  accumulator: SplatWeightedAccumulator, value: f32, weighted: f32, roundingMask: u32
) -> SplatWeightedAccumulator {
  if (!accumulator.extreme && abs(value) <= SPLAT_WEIGHTED_ORDINARY_MAXIMUM &&
      !wouldSplatWeightedSumOverflow(accumulator.sum.x, weighted)) {
    return SplatWeightedAccumulator(
      addSplatCompensatedValue(accumulator.sum, weighted), false,
      min(accumulator.minimum, value), max(accumulator.maximum, value), 0.0, false);
  }
  return addSplatExtremeWeightedValue(accumulator, value, weighted, roundingMask);
}

fn addSplatExtremeWeightedValue(
  accumulator: SplatWeightedAccumulator, value: f32, weighted: f32, roundingMask: u32
) -> SplatWeightedAccumulator {
  var sum = accumulator.sum;
  var scaled = accumulator.scaled;
  var correctionResidual = accumulator.correctionResidual;
  var term = getSplatRounded(weighted, roundingMask);
  if (!scaled && wouldSplatWeightedSumOverflow(sum.x, term)) {
    sum = vec2f(scaleSplatWeightedValue(sum.x), scaleSplatWeightedValue(sum.y));
    correctionResidual = scaleSplatWeightedValue(correctionResidual);
    scaled = true;
  }
  if (scaled) {
    term = scaleSplatWeightedValue(term);
  }
  let high = getSplatRounded(sum.x + term, roundingMask);
  let error = getSplatAdditionRoundingError(sum.x, term, high);
  let correction = getSplatRounded(sum.y + error, roundingMask);
  correctionResidual += getSplatAdditionRoundingError(sum.y, error, correction);
  sum = vec2f(high, correction);
  if (scaled && (bitcast<u32>(correctionResidual) & 0x7fffffffu) == 0u) {
    // A zero pair also needs a zero residual before the scale can be cleared.
    let highWord = bitcast<u32>(sum.x);
    let correctionWord = bitcast<u32>(sum.y);
    if (((highWord | correctionWord) & 0x7fffffffu) == 0u ||
        (highWord ^ correctionWord) == 0x80000000u) {
      sum = vec2f(0.0);
      scaled = false;
    }
  }
  return SplatWeightedAccumulator(
    sum, scaled,
    min(accumulator.minimum, value), max(accumulator.maximum, value), correctionResidual, true);
}

fn getSplatWeightedTotal(sum: vec2f, correctionResidual: f32, roundingMask: u32) -> f32 {
  if (correctionResidual == 0.0) { return getSplatCompensated(sum); }
  return getSplatRounded(getSplatCompensated(sum), roundingMask) + correctionResidual;
}

fn getSplatWeightedNumerator(
  accumulator: SplatWeightedAccumulator, divisor: f32, roundingMask: u32
) -> vec2f {
  let sum = accumulator.sum;
  let correctionResidual = accumulator.correctionResidual;
  if (accumulator.scaled) {
    return vec2f(getSplatWeightedTotal(sum, correctionResidual, roundingMask), 0x1p17f);
  }
  if (wouldSplatWeightedSumOverflow(sum.x, sum.y) ||
      (correctionResidual != 0.0 && wouldSplatWeightedSumOverflow(
        getSplatRounded(getSplatCompensated(sum), roundingMask), correctionResidual))) {
    let scaled = vec2f(scaleSplatWeightedValue(sum.x), scaleSplatWeightedValue(sum.y));
    return vec2f(getSplatWeightedTotal(
      scaled, scaleSplatWeightedValue(correctionResidual), roundingMask), 0x1p17f);
  }
  let numerator = getSplatWeightedTotal(sum, correctionResidual, roundingMask);
  // For a divisor below one, rounding the numerator and divisor independently can overflow
  // the division even when the exact mean is finite.
  if (divisor < 1.0 && abs(numerator) >= divisor * 0x1p127f) {
    return vec2f(scaleSplatWeightedValue(numerator), 0x1p17f);
  }
  return vec2f(numerator, 1.0);
}

fn roundSplatWeightedQuotient(
  accumulator: SplatWeightedAccumulator, numerator: f32, divisor: f32, nativeMean: f32
) -> f32 {
  // Keep native division for ordinary values. Beyond the raster's former 2^111 split,
  // opposing signs can leave a residual that needs reproducible final rounding.
  if (accumulator.minimum >= 0.0 || accumulator.maximum <= 0.0 ||
      !accumulator.extreme) {
    return nativeMean;
  }
  let numeratorWord = bitcast<u32>(numerator);
  let divisorWord = bitcast<u32>(divisor);
  let numeratorExponent = (numeratorWord >> 23u) & 0xffu;
  let divisorExponent = (divisorWord >> 23u) & 0xffu;
  if (numeratorExponent == 0u || numeratorExponent == 0xffu ||
      divisorExponent == 0u || divisorExponent == 0xffu) {
    return nativeMean;
  }

  // Normalize the ratio of the 24-bit significands to [1, 2).
  let numeratorSignificand = (numeratorWord & 0x7fffffu) | 0x800000u;
  let divisorSignificand = (divisorWord & 0x7fffffu) | 0x800000u;
  let shift = select(0u, 1u, numeratorSignificand < divisorSignificand);
  let biasedExponent = i32(numeratorExponent) - i32(divisorExponent) + 127 - i32(shift);
  if (biasedExponent <= 0 || biasedExponent >= 255) { return nativeMean; }

  // Four base-64 digits give the 23 fraction bits and one guard bit. The
  // remainder is below the 24-bit divisor, so shifting it by six fits a u32.
  var remainder = (numeratorSignificand << shift) - divisorSignificand;
  var quotient = 1u;
  for (var digitIndex = 0u; digitIndex < 4u; digitIndex++) {
    let dividend = remainder << 6u;
    let digit = dividend / divisorSignificand;
    remainder = dividend - digit * divisorSignificand;
    quotient = (quotient << 6u) | digit;
  }
  let significand = quotient >> 1u;
  let roundUp = (quotient & 1u) != 0u && (remainder != 0u || (significand & 1u) != 0u);
  // Adding the rounded fraction carries into the exponent at a binade boundary.
  let fraction = (significand & 0x7fffffu) + select(0u, 1u, roundUp);
  let magnitude = (u32(biasedExponent) << 23u) + fraction;
  return bitcast<f32>((numeratorWord & 0x80000000u) | magnitude);
}

fn restoreSplatWeightedMean(accumulator: SplatWeightedAccumulator, mean: f32, scale: f32) -> f32 {
  if (scale == 1.0) { return mean; }
  // Keep the weighted mean in its convex range before restoring the scale.
  return clamp(mean, accumulator.minimum * 0x1p-17f, accumulator.maximum * 0x1p-17f) * scale;
}
`;
