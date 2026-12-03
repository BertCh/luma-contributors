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

fn carryImpactExponent(fraction: f32, exponent: i32) -> f32 {
  let parts = frexp(fraction);
  let resultExponent = exponent + parts.exp;
  let sign = bitcast<u32>(fraction) & 0x80000000u;
  if (fraction == 0.0 || resultExponent < -149) {
    return bitcast<f32>(sign);
  }
  if (resultExponent > 128) {
    return bitcast<f32>(sign | 0x7f800000u);
  }
  // Keep the first scale normal and finite even at the ends of the float32 range.
  let firstExponent = clamp(resultExponent, -125, 126);
  return ldexp(ldexp(parts.fract, firstExponent), resultExponent - firstExponent);
}

fn impactProductMayOverflow(coefficient: f32, multiplier: f32) -> bool {
  let coefficientExponent = (bitcast<u32>(coefficient) >> 23u) & 255u;
  let multiplierExponent = (bitcast<u32>(multiplier) >> 23u) & 255u;
  // The two frexp exponents sum to the biased sum minus 252. A sum of 128
  // can be at the edge of the float32 range. Stay on the original path below it.
  return coefficientExponent + multiplierExponent >= 380u &&
    max(coefficientExponent, multiplierExponent) < 255u;
}

fn averageWideImpact(coefficient: f32, multiplier: f32) -> f32 {
  if (multiplier == ROWS) { return coefficient; }
  let coefficientParts = getImpactFloatParts(coefficient);
  let multiplierParts = getImpactFloatParts(multiplier);
  return carryImpactExponent(coefficientParts.fraction * multiplierParts.fraction / ROWS,
    coefficientParts.exponent + multiplierParts.exponent);
}

struct ImpactEstimate {
  value: f32,
  relativeError: f32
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
  return ImpactEstimate(carryImpactExponent(quotient,
    rhoParts.exponent + normParts.exponent + coefficient.exponent + accumulatorParts.exponent),
    relativeError);
}

fn refineLagImpact(rho: f32, norm: f32, coefficient: f32, original: f32, series: u32) -> f32 {
  // The infinity norm from the traces has a clear sign bit. Use that runtime bit
  // as an integer barrier so each high word is rounded before its residual is read.
  let roundingMask = bitcast<u32>(norm) & 0x80000000u;
  let rhoParts = getImpactFloatParts(rho);
  let normParts = getImpactFloatParts(norm);
  let coefficientParts = getImpactFloatParts(coefficient);
  let rhoFraction = rhoParts.fraction * normParts.fraction;
  let rhoExponent = rhoParts.exponent + normParts.exponent;
  let scaledRho = carryImpactExponent(rhoFraction, rhoExponent);
  let rhoResidual = carryImpactExponent(
    getMultiplicationRoundingError(rhoParts.fraction, normParts.fraction, rhoFraction), rhoExponent);
  let ratio = abs(scaledRho) + abs(rhoResidual);
  // Error propagation also applies above unit magnitude for a finite polynomial.
  if (!isFiniteValue(ratio)) {
    return original;
  }
  var leading = 0.0;
  var correction = 0.0;
  var errorBound = 0.0;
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
  if (!isFiniteValue(estimate.value) || abs(estimate.value) < 0x1p-126 ||
      !(estimate.relativeError <= IMPACT_TOLERANCE / (1.0 + IMPACT_TOLERANCE))) {
    return original;
  }
  // Replace a finite legacy word only when even the nearest end of the
  // interval proves it outside tolerance. Keep borderline legacy words.
  let relativeLimit = (IMPACT_TOLERANCE + (1.0 + IMPACT_TOLERANCE) * estimate.relativeError) *
    (1.0 + 8.0 * IMPACT_EPSILON);
  if (!isFiniteValue(original) ||
      abs(original - estimate.value) > relativeLimit * abs(estimate.value)) {
    return estimate.value;
  }
  return original;
}
`;
}
