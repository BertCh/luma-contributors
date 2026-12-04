// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE} from './spatial-weights-traces-parameters';

/** Extreme arithmetic for the bounded impacts kernel. Uses its ROWS and trace bindings. @internal */
export function getSpatialLagImpactsExtremeWGSL(maximumPower: number): string {
  return /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${ROUNDED_DIFFERENCE_WGSL}
${UINT64_WGSL}
const IMPACT_EPSILON: f32 = 0x1p-23;
const IMPACT_TOLERANCE: f32 = ${SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE};
// Even the largest binary32 significand is finite at this frexp exponent.
const IMPACT_MAXIMUM_FINITE_EXPONENT: i32 = 128;
const INDIRECT_IMPACT_SERIES: u32 = 0u;
const TOTAL_IMPACT_SERIES: u32 = 1u;
const DIRECT_IMPACT_SERIES: u32 = 2u;

struct ImpactFloatParts {
  fraction: f32,
  exponent: i32
}

fn getImpactFloatParts(value: f32) -> ImpactFloatParts {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude > 0u && magnitude < 0x00800000u) {
    // Decode the input before doing float arithmetic, which may flush a subnormal to zero.
    let parts = frexp(f32(magnitude));
    return ImpactFloatParts(select(parts.fract, -parts.fract, (bits >> 31u) != 0u), parts.exp - 149);
  }
  let parts = frexp(value);
  return ImpactFloatParts(parts.fract, parts.exp);
}

fn getImpactSignificand(parts: ImpactFloatParts) -> u32 {
  // Each nonzero fraction is normalized to [.5, 1) in magnitude.
  return (bitcast<u32>(parts.fraction) & 0x007fffffu) | 0x00800000u;
}

fn isImpactBoundSatisfied(rho: f32, norm: f32, boundBits: u32) -> bool {
  let rhoBits = bitcast<u32>(rho) & 0x7fffffffu;
  let normBits = bitcast<u32>(norm);
  let normMagnitude = normBits & 0x7fffffffu;
  if (boundBits == 0u || boundBits >= 0x7f800000u ||
      rhoBits >= 0x7f800000u || normMagnitude >= 0x7f800000u ||
      (normBits > 0x80000000u)) {
    return false;
  }
  if (rhoBits == 0u || normMagnitude == 0u) {
    return true;
  }
  let rhoParts = getImpactFloatParts(rho);
  let normParts = getImpactFloatParts(norm);
  let boundParts = getImpactFloatParts(bitcast<f32>(boundBits));
  let shift = boundParts.exponent - rhoParts.exponent - normParts.exponent;
  // The product of normalized fractions is in [.25, 1). Only two aligned
  // exponents can overlap. Compare the complete 48-bit product in that case.
  if (shift > 0) { return true; }
  if (shift < -1) { return false; }
  let product = multiplyUint32Wide(getImpactSignificand(rhoParts), getImpactSignificand(normParts));
  let limit = shiftLeftUint64(vec2<u32>(0u, getImpactSignificand(boundParts)), u32(24 + shift));
  return isLessUint64(product, limit);
}

fn publishImpact(parts: ImpactFloatParts) -> f32 {
  let sign = bitcast<u32>(parts.fraction) & 0x80000000u;
  if (parts.fraction == 0.0 || parts.exponent < -149) {
    return bitcast<f32>(sign);
  }
  if (parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT) {
    return bitcast<f32>(sign | 0x7f800000u);
  }
  // Keep the first scale normal and finite even at the ends of the float32 range.
  let firstExponent = clamp(parts.exponent, -125, 126);
  return ldexp(ldexp(parts.fraction, firstExponent), parts.exponent - firstExponent);
}

fn carryImpactExponent(fraction: f32, exponent: i32) -> f32 {
  if (fraction == 0.0) {
    return bitcast<f32>(bitcast<u32>(fraction) & 0x80000000u);
  }
  let parts = frexp(fraction);
  return publishImpact(ImpactFloatParts(parts.fract, exponent + parts.exp));
}

fn impactProductMayOverflow(coefficient: f32, multiplier: f32) -> bool {
  let coefficientExponent = (bitcast<u32>(coefficient) >> 23u) & 255u;
  let multiplierExponent = (bitcast<u32>(multiplier) >> 23u) & 255u;
  // The two frexp exponents sum to the biased sum minus 252. A sum of 128
  // can be at the edge of the float32 range. Stay on the original path below it.
  return coefficientExponent + multiplierExponent >= 380u &&
    max(coefficientExponent, multiplierExponent) < 255u;
}

fn getAverageWideImpactParts(coefficient: f32, multiplier: f32) -> ImpactFloatParts {
  let coefficientParts = getImpactFloatParts(coefficient);
  let multiplierParts = getImpactFloatParts(multiplier);
  let parts = frexp(coefficientParts.fraction * multiplierParts.fraction / ROWS);
  return ImpactFloatParts(parts.fract,
    coefficientParts.exponent + multiplierParts.exponent + parts.exp);
}

fn averageWideImpact(coefficient: f32, multiplier: f32) -> f32 {
  if (multiplier == ROWS) { return coefficient; }
  return publishImpact(getAverageWideImpactParts(coefficient, multiplier));
}

fn subtractWideImpacts(total: ImpactFloatParts, direct: ImpactFloatParts, roundingMask: u32) -> f32 {
  // Align to the larger exponent so neither significand has to scale up.
  let commonExponent = max(total.exponent, direct.exponent);
  let alignedTotal = ldexp(total.fraction, total.exponent - commonExponent);
  let alignedDirect = ldexp(direct.fraction, direct.exponent - commonExponent);
  let difference = getRoundedDifference(alignedTotal, alignedDirect, roundingMask);
  if (difference == 0.0) { return 0.0; }
  return carryImpactExponent(difference, commonExponent);
}

struct ImpactEstimate {
  parts: ImpactFloatParts,
  relativeError: f32
}

fn canCertifyExactImpactOperand(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  // Nonzero operands of magnitude at least 2^-39 keep the rounding residuals
  // in the range covered by the shared addition and multiplication helpers.
  return magnitude == 0u || (magnitude >= 0x2c000000u && magnitude < 0x7f800000u);
}

fn estimateImpact(rhoParts: ImpactFloatParts, normParts: ImpactFloatParts,
    coefficient: ImpactFloatParts, accumulator: f32, accumulatorError: f32,
    roundingMask: u32) -> ImpactEstimate {
  let accumulatorParts = getImpactFloatParts(accumulator);
  let scaledRho = bitcast<f32>(bitcast<u32>(rhoParts.fraction * normParts.fraction) ^ roundingMask);
  let scaledAccumulator = bitcast<f32>(bitcast<u32>(scaledRho * accumulatorParts.fraction) ^ roundingMask);
  let numerator = bitcast<f32>(bitcast<u32>(scaledAccumulator * coefficient.fraction) ^ roundingMask);
  let quotient = bitcast<f32>(bitcast<u32>(numerator / ROWS) ^ roundingMask);
  let backProduct = bitcast<f32>(bitcast<u32>(quotient * ROWS) ^ roundingMask);
  // All significand products and the back product are normal. Their residuals
  // and the division's back-substitution error bound the publication error.
  let rhoError = abs(getMultiplicationRoundingError(rhoParts.fraction, normParts.fraction, scaledRho));
  let scaledError = abs(getMultiplicationRoundingError(scaledRho, accumulatorParts.fraction, scaledAccumulator));
  let productError = abs(getMultiplicationRoundingError(scaledAccumulator, coefficient.fraction, numerator));
  let divisionError = abs(getRoundedDifference(numerator, backProduct, roundingMask)) +
    abs(getMultiplicationRoundingError(quotient, ROWS, backProduct));
  let relativeError = (accumulatorError / abs(accumulator) + rhoError / abs(scaledRho) +
    scaledError / abs(scaledAccumulator) + productError / abs(numerator) +
    divisionError / abs(backProduct)) * (1.0 + 32.0 * IMPACT_EPSILON);
  let parts = frexp(quotient);
  let exponent = rhoParts.exponent + normParts.exponent + coefficient.exponent +
    accumulatorParts.exponent + parts.exp;
  return ImpactEstimate(ImpactFloatParts(parts.fract, exponent), relativeError);
}

fn refineLagImpact(rho: f32, norm: f32, coefficient: f32, original: f32, series: u32,
    allowExceptionalResults: bool) -> f32 {
  // The infinity norm from the traces has a clear sign bit. Use that runtime bit
  // as an integer barrier so each high word is rounded before its residual is read.
  let roundingMask = bitcast<u32>(norm) & 0x80000000u;
  let rhoParts = getImpactFloatParts(rho);
  let normParts = getImpactFloatParts(norm);
  let coefficientParts = getImpactFloatParts(coefficient);
  let rhoFraction = rhoParts.fraction * normParts.fraction;
  let rhoExponent = rhoParts.exponent + normParts.exponent;
  let scaledRho = carryImpactExponent(rhoFraction, rhoExponent);
  let rhoFractionError = getMultiplicationRoundingError(rhoParts.fraction, normParts.fraction, rhoFraction);
  let rhoResidual = carryImpactExponent(rhoFractionError, rhoExponent);
  let ratio = abs(scaledRho) + abs(rhoResidual);
  // Error propagation also applies above unit magnitude for a finite polynomial.
  if (!isFiniteValue(ratio)) {
    return original;
  }
  var leading = 0.0;
  var correction = 0.0;
  var errorBound = 0.0;
  var exactSeries = allowExceptionalResults && rhoFractionError == 0.0 && scaledRho != 0.0 &&
    canCertifyExactImpactOperand(scaledRho);
  for (var step = ${maximumPower + 1}u; step > 0u; step--) {
    let power = step - 1u;
    var traceValue = 0.0;
    var sumValue = ROWS;
    if (power > 0u) {
      if (series == DIRECT_IMPACT_SERIES) {
        sumValue = powerTraces[powerTracesOffset + power - 1u];
      } else {
        sumValue = powerSums[powerSumsOffset + power - 1u];
        if (series == INDIRECT_IMPACT_SERIES) {
          traceValue = powerTraces[powerTracesOffset + power - 1u];
        }
      }
    } else if (series == INDIRECT_IMPACT_SERIES) {
      break;
    }
    let difference = getRoundedDifference(sumValue, traceValue, roundingMask);
    let product = bitcast<f32>(bitcast<u32>(leading * scaledRho) ^ roundingMask);
    let next = getRoundedDifference(product, -difference, roundingMask);
    let differenceError = getAdditionRoundingError(sumValue, -traceValue, difference);
    let productError = getMultiplicationRoundingError(leading, scaledRho, product);
    let sumError = getAdditionRoundingError(product, difference, next);
    if (exactSeries) {
      // The previous step already certified leading. Restrict the other operands and
      // results so that a zero residual cannot be an underflow or nonfinite sentinel.
      exactSeries = canCertifyExactImpactOperand(sumValue) && canCertifyExactImpactOperand(traceValue) &&
        canCertifyExactImpactOperand(product) && canCertifyExactImpactOperand(difference) &&
        canCertifyExactImpactOperand(next) && differenceError == 0.0 && productError == 0.0 &&
        sumError == 0.0;
    }
    let propagated = correction * scaledRho;
    let rhoError = leading * rhoResidual;
    let correctionMagnitude = abs(propagated) + abs(rhoError) + abs(differenceError) +
      abs(productError) + abs(sumError);
    // The new residual includes the high-word rounding errors. Bound rounding of its
    // products and additions, the omitted correction * rhoResidual cross term, and the
    // shared helpers' tiny omissions. The inflation covers rounding in the bound itself.
    errorBound = (errorBound * ratio + 8.0 * IMPACT_EPSILON * correctionMagnitude +
      abs(correction) * abs(rhoResidual) + 0x1p-103 * (abs(leading) + abs(correction)) +
      0x1p-101) * (1.0 + 16.0 * IMPACT_EPSILON);
    correction = propagated + rhoError + differenceError + productError + sumError;
    leading = next;
  }
  if (exactSeries && leading == 0.0) {
    return 0.0;
  }
  let accumulator = getRoundedDifference(leading, -correction, roundingMask);
  if (!isFiniteValue(accumulator) || accumulator == 0.0 || !isFiniteValue(errorBound)) {
    return original;
  }
  let accumulatorError = errorBound + abs(getAdditionRoundingError(leading, correction, accumulator));
  let unit = ImpactFloatParts(0.5, 1);
  var estimate: ImpactEstimate;
  if (series == INDIRECT_IMPACT_SERIES) {
    estimate = estimateImpact(rhoParts, normParts, coefficientParts, accumulator, accumulatorError, roundingMask);
  } else {
    estimate = estimateImpact(unit, unit, coefficientParts, accumulator, accumulatorError, roundingMask);
  }
  if (!(estimate.relativeError <= IMPACT_TOLERANCE / (1.0 + IMPACT_TOLERANCE))) {
    return original;
  }
  if (allowExceptionalResults && estimate.parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT) {
    // Certify overflow only when the lower magnitude bound is at least 2^128.
    // With the admitted relative error, exponent 130 or larger always clears that
    // bound. At 129, 2^128 corresponds to a significand of .5. Allow for rounding
    // when forming the lower bound as well.
    let minimumFraction = abs(estimate.parts.fraction) *
      (1.0 - estimate.relativeError - 4.0 * IMPACT_EPSILON);
    if (estimate.parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT + 1 || minimumFraction >= 0.5) {
      return publishImpact(estimate.parts);
    }
    return original;
  }
  let estimatedValue = publishImpact(estimate.parts);
  if (!isFiniteValue(estimatedValue) || abs(estimatedValue) < 0x1p-126) {
    return original;
  }
  // Replace a finite legacy word only when even the nearest end of the
  // interval proves it outside tolerance. Keep borderline legacy words.
  let relativeLimit = (IMPACT_TOLERANCE + (1.0 + IMPACT_TOLERANCE) * estimate.relativeError) *
    (1.0 + 8.0 * IMPACT_EPSILON);
  if (!isFiniteValue(original) ||
      abs(original - estimatedValue) > relativeLimit * abs(estimatedValue)) {
    return estimatedValue;
  }
  return original;
}
`;
}
