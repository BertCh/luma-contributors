// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Scaled catchment sums. Terms stay in mantissa/exponent form until the final division or
 * publication, so a tiny captured demand can still produce a normal supply-to-demand ratio.
 * The caller supplies isFiniteBits and getScaledQuotient.
 * @internal
 */
export const CATCHMENT_MAGNITUDE_WGSL = /* wgsl */ `
struct CatchmentValue {
  mantissa: f32,
  exponent: i32,
}

fn getCatchmentExponent(value: f32) -> i32 {
  return i32((bitcast<u32>(value) >> 23u) & 0xffu) - 127;
}

fn isNormalCatchmentFactor(exponent: i32) -> bool {
  return exponent >= -126 && exponent <= 127;
}

fn canFormCatchmentTerm(value: f32, weight: f32, squared: bool, divisor: f32) -> bool {
  let valueExponent = getCatchmentExponent(value);
  let weightExponent = getCatchmentExponent(weight);
  let divisorExponent = getCatchmentExponent(divisor);
  if (value == 0.0 || weight == 0.0) {
    return isFiniteBits(weight) && isNormalCatchmentFactor(divisorExponent);
  }
  if (!isNormalCatchmentFactor(valueExponent) || !isNormalCatchmentFactor(weightExponent) ||
      !isNormalCatchmentFactor(divisorExponent)) {
    return false;
  }
  let firstProductExponent = valueExponent + weightExponent;
  let squareExponent = 2 * weightExponent;
  let productExponent = firstProductExponent + select(0, weightExponent, squared);
  let quotientExponent = productExponent - divisorExponent;
  // Each factor's significand is in [1, 2). Leave headroom for multiplying them, for
  // either grouping of the three factors, and for dividing by the divisor's significand.
  return firstProductExponent >= -126 && firstProductExponent <= 125 &&
    (!squared || (squareExponent >= -126 && squareExponent <= 125)) &&
    productExponent >= -126 && productExponent <= 124 &&
    quotientExponent >= -125 && quotientExponent <= 124;
}

fn canAddCatchmentTerm(sum: f32, contribution: f32) -> bool {
  let exponent = getCatchmentExponent(contribution);
  // Two magnitudes strictly below 2^127 cannot overflow when added.
  return getCatchmentExponent(sum) < 127 &&
    (contribution == 0.0 || (exponent >= -126 && exponent < 127));
}

fn getCatchmentValue(value: f32, exponent: i32) -> CatchmentValue {
  if (value == 0.0 || !isFiniteBits(value)) { return CatchmentValue(value, 0); }
  let parts = frexp(value);
  return CatchmentValue(parts.fract, exponent + parts.exp);
}

fn addCatchmentValues(left: CatchmentValue, right: CatchmentValue) -> CatchmentValue {
  if (left.mantissa == 0.0) { return right; }
  if (right.mantissa == 0.0) { return left; }
  if (!isFiniteBits(left.mantissa) || !isFiniteBits(right.mantissa)) {
    return CatchmentValue(left.mantissa + right.mantissa, 0);
  }
  let exponent = max(left.exponent, right.exponent);
  let leftShift = left.exponent - exponent;
  let rightShift = right.exponent - exponent;
  // Beyond this gap the smaller term cannot affect the rounded mantissa.
  if (leftShift < -25) { return right; }
  if (rightShift < -25) { return left; }
  return getCatchmentValue(ldexp(left.mantissa, leftShift) + ldexp(right.mantissa, rightShift), exponent);
}

fn getCatchmentQuotient(numerator: CatchmentValue, denominator: CatchmentValue) -> f32 {
  if (!isFiniteBits(numerator.mantissa) || !isFiniteBits(denominator.mantissa)) {
    return numerator.mantissa / denominator.mantissa;
  }
  return getScaledQuotient(numerator.mantissa, denominator.mantissa, 1.0,
    numerator.exponent - denominator.exponent);
}
`;

/** A selection record stores either the original sum or a mantissa with a nonzero exponent. @internal */
export const CATCHMENT_SELECTION_WGSL = /* wgsl */ `
fn readCatchmentSelection(row: u32) -> CatchmentValue {
  return CatchmentValue(selection[selectionOffset + row],
    selectionExponents[selectionExponentsOffset + row]);
}
`;

/** Facility ratios preserve an unrepresentable exponent until demand-side weighting. @internal */
export const CATCHMENT_RATIO_WGSL = /* wgsl */ `
fn getCatchmentRatio(available: f32, captured: CatchmentValue) -> CatchmentValue {
  if (!(captured.mantissa > 0.0)) { return CatchmentValue(0.0, 0); }
  if (!isFiniteBits(available) || !isFiniteBits(captured.mantissa) || available == 0.0) {
    return CatchmentValue(available / captured.mantissa, 0);
  }
  let supplyParts = getCatchmentValue(available, 0);
  let demandParts = getCatchmentValue(captured.mantissa, captured.exponent);
  let ratio = getCatchmentValue(supplyParts.mantissa / demandParts.mantissa,
    supplyParts.exponent - demandParts.exponent);
  if (isNormalCatchmentFactor(ratio.exponent - 1)) {
    // Keep the legacy f32 score path for ratios that can be represented as normal values.
    return CatchmentValue(ldexp(ratio.mantissa, ratio.exponent), 0);
  }
  return ratio;
}

fn publishCatchmentRatio(ratio: CatchmentValue) -> f32 {
  if (ratio.exponent == 0) { return ratio.mantissa; }
  let sign = bitcast<u32>(ratio.mantissa) & 0x80000000u;
  if (ratio.exponent > 128) { return bitcast<f32>(sign | 0x7f800000u); }
  if (ratio.exponent < -149) { return bitcast<f32>(sign); }
  return ldexp(ratio.mantissa, ratio.exponent);
}
`;
