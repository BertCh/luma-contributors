// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_RASTER_INUNDATION_RECORD_MINIMUM_TIME_STEP_SECONDS,
  GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED,
  GPU_RASTER_INUNDATION_RECORD_VALIDITY,
  INUNDATION_RECORD_FLOAT_PLANES,
  INUNDATION_RECORD_PARAMETER_WORD,
  INUNDATION_RECORD_STEP_PLANES
} from './inundation-record-parameters';

type InundationInputName = 'depth' | 'velocityMagnitude';

const NEVER_ARRIVED = `${GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED}u`;
const MINIMUM_TIME_STEP = getWGSLFloatLiteral(
  GPU_RASTER_INUNDATION_RECORD_MINIMUM_TIME_STEP_SECONDS
);

function getPlaneIndex(
  plane: (typeof INUNDATION_RECORD_FLOAT_PLANES | typeof INUNDATION_RECORD_STEP_PLANES)[number]
): string {
  const floatPlane = INUNDATION_RECORD_FLOAT_PLANES.findIndex(name => name === plane);
  if (floatPlane >= 0) return `statisticsOffset + ${floatPlane}u * INVOCATION_COUNT + index`;
  const stepPlane = INUNDATION_RECORD_STEP_PLANES.findIndex(name => name === plane);
  return `stepsOffset + ${stepPlane}u * INVOCATION_COUNT + index`;
}

export const INUNDATION_RECORD_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${UINT64_WGSL}
const MAXIMUM_DURATION_STEPS: u32 = 0xffffffffu;
const MAXIMUM_FINITE: f32 = 0x1.fffffep127f;
// Calibration operates at one eighth of the output scale. Raising the exponent by three
// restores a normal result exactly after the scaled bits pass the float32 range check.
const CALIBRATION_EXPONENT_SHIFT: u32 = 25165824u; // Three units in the exponent field.
const MAXIMUM_SCALED_CALIBRATION_BITS: u32 = 2113929215u; // 0x7dffffff, the bits of MAXIMUM_FINITE / 8.

// For large same-sign operands, subtract the larger from MAXIMUM_FINITE.
// The difference is exact because the two operands are within a factor of two.
fn canAddInundationValues(first: f32, second: f32) -> bool {
  if ((first < 0.0) != (second < 0.0)) { return true; }
  let larger = max(abs(first), abs(second));
  if (larger <= 0.5 * MAXIMUM_FINITE) { return true; }
  return min(abs(first), abs(second)) <= MAXIMUM_FINITE - larger;
}

fn getInundationAdditionError(first: f32, second: f32, sum: f32) -> f32 {
  // At small absolute scales, keep normal intervals inside the shared helper's range.
  // When one operand was rounded away, it is already the correction.
  if (min(abs(first), abs(second)) < 0x1p-103f) {
    if (sum == first) { return second; }
    if (sum == second) { return first; }
    if (max(abs(first), abs(second)) < 0x1p-76f) {
      let scale = 0x1p24f;
      return getAdditionRoundingError(first * scale, second * scale, sum * scale) * 0x1p-24f;
    }
  }
  return getAdditionRoundingError(first, second, sum);
}

fn getInundationSignificand(fraction: f32) -> u32 {
  return (bitcast<u32>(fraction) & 0x7fffffu) | 0x800000u;
}

fn canMultiplyInundationSignificands(first: f32, second: f32, third: f32, exponent: i32) -> bool {
  // The fractions are in [0.5, 1). Only these two exponents straddle the finite limit.
  if (exponent <= 128) { return true; }
  if (exponent > 130) { return false; }
  let pair = multiplyUint32Wide(getInundationSignificand(first), getInundationSignificand(second));
  let thirdSignificand = getInundationSignificand(third);
  let lower = multiplyUint32Wide(pair.y, thirdSignificand);
  let upper = addUint64(multiplyUint32Wide(pair.x, thirdSignificand), vec2<u32>(0u, lower.x));
  // The exact product is a 72-bit integer scaled by 2^(exponent - 72).
  // MAXIMUM_FINITE is 0xffffff * 2^104, so its low word in those units is zero.
  let limit = shiftLeftUint64(vec2<u32>(0u, 0xffffffu), u32(144 - exponent));
  return isLessUint64(upper, limit) || (all(upper == limit) && lower.y == 0u);
}

// Returns -1 when the product would overflow. Work in normalized significands on the
// extreme path so that neither squaring speed first nor forming a partial product can overflow.
fn getInundationProduct(first: f32, second: f32, third: f32) -> f32 {
  if (first == 0.0 || second == 0.0 || third == 0.0) { return 0.0; }
  if (max(max(first, second), third) <= 0x1p40f &&
      min(min(first, second), third) >= 0x1p-40f) {
    return first * second * third;
  }
  let firstParts = frexp(first);
  let secondParts = frexp(second);
  let thirdParts = frexp(third);
  let exponentSum = firstParts.exp + secondParts.exp + thirdParts.exp;
  if (!canMultiplyInundationSignificands(firstParts.fract, secondParts.fract, thirdParts.fract, exponentSum)) {
    return -1.0;
  }
  let product = frexp(firstParts.fract * secondParts.fract * thirdParts.fract);
  let exponent = exponentSum + product.exp;
  // A rounded intermediate may put the approximation over the limit after the exact test passed.
  if (exponent > 128) { return MAXIMUM_FINITE; }
  if (exponent < -149) { return 0.0; }
  // Splitting the positive shift keeps the power-of-two factor finite even at exponent 128.
  let firstShift = min(exponent, 126);
  return ldexp(ldexp(product.fract, firstShift), exponent - firstShift);
}

// A positive product at these exponents, its limit, and the integer part of the
// offset all fit in u64 when expressed in units of the exact product's last place.
fn canCalibrateLargePositiveProduct(raw: f32, scale: f32, offset: f32, exponent: i32) -> bool {
  let product = multiplyUint32Wide(getInundationSignificand(raw), getInundationSignificand(scale));
  let limit = shiftLeftUint64(vec2<u32>(0u, 0xffffffu), u32(152 - exponent));
  let offsetBits = bitcast<u32>(offset);
  let offsetMagnitude = offsetBits & 0x7fffffffu;
  if (offsetMagnitude == 0u) { return isLessOrEqualUint64(product, limit); }

  // Normal offset units are significand * 2^(biasedExponent - 150 - (exponent - 48)).
  // A subnormal offset is always fractional at these product exponents.
  let offsetShift = i32(offsetMagnitude >> 23u) - 102 - exponent;
  let offsetSignificand = getInundationSignificand(offset);
  var offsetWhole = vec2<u32>(0u, 0u);
  var offsetHasFraction = false;
  if (offsetShift >= 0) {
    offsetWhole = shiftLeftUint64(vec2<u32>(0u, offsetSignificand), u32(offsetShift));
  } else {
    let shift = min(24u, u32(-offsetShift));
    offsetWhole.y = offsetSignificand >> shift;
    offsetHasFraction = (offsetWhole.y << shift) != offsetSignificand;
  }
  if ((offsetBits & 0x80000000u) != 0u) {
    return isLessOrEqualUint64(product, addUint64(limit, offsetWhole));
  }
  let available = subtractUint64(limit, offsetWhole);
  return isLessUint64(product, available) || (all(product == available) && !offsetHasFraction);
}

fn calibrateInundationValue(raw: f32, scale: f32, offset: f32) -> f32 {
  if (raw == 0.0 || scale == 0.0) { return offset; }
  let rawParts = frexp(raw);
  let scaleParts = frexp(scale);
  let exponent = rawParts.exp + scaleParts.exp;
  let negativeProduct = (raw < 0.0) != (scale < 0.0);
  if (exponent < 127 && abs(offset) <= 0.5 * MAXIMUM_FINITE) {
    let magnitude = getInundationProduct(abs(raw), abs(scale), 1.0);
    return select(magnitude, -magnitude, negativeProduct) + offset;
  }
  // Even the smallest product at the next exponent exceeds twice the finite limit.
  if (exponent > 130) { return -1.0; }
  if (!negativeProduct && exponent >= 127 && !canCalibrateLargePositiveProduct(raw, scale, offset, exponent)) {
    return -1.0;
  }
  if (exponent < 100) {
    // With this large an offset, the product is below half an ulp of the offset.
    return select(offset, -1.0, offset == MAXIMUM_FINITE && !negativeProduct);
  }

  // Carry the multiplication error and add the offset at one eighth of their original
  // scale, so a finite final value can survive cancellation of an oversized product.
  let fraction = rawParts.fract * scaleParts.fract;
  let product = ldexp(fraction, exponent - 3);
  let productError = ldexp(getMultiplicationRoundingError(rawParts.fract, scaleParts.fract, fraction), exponent - 3);
  let scaledOffset = offset * 0.125;
  let sum = product + scaledOffset;
  let additionError = getInundationAdditionError(product, scaledOffset, sum);
  let correction = productError + additionError;
  let limit = bitcast<f32>(MAXIMUM_SCALED_CALIBRATION_BITS);
  if (!negativeProduct && exponent < 127 && sum >= 0.5 * limit) {
    let headroom = limit - sum;
    // An offset small enough to disappear during scaling can still exceed an exact limit.
    let lostPositiveOffset = offset > 0.0 && scaledOffset == 0.0 && sum == limit;
    if (correction > headroom || (correction == headroom &&
        (getInundationAdditionError(productError, additionError, correction) > 0.0 || lostPositiveOffset))) {
      return -1.0;
    }
  }
  let calibrated = sum + correction;
  let calibratedBits = bitcast<u32>(calibrated);
  if ((calibratedBits & 0x7fffffffu) == 0u) { return 0.0; }
  // Check the rounded result in integer space before restoring the exponent. This rejects
  // negative results and prevents a compiler from folding the final scale into an overflowing
  // floating-point expression. Only a subnormal scaled result needs native multiplication.
  if (calibratedBits > MAXIMUM_SCALED_CALIBRATION_BITS) { return -1.0; }
  if (calibratedBits < 0x800000u) { return calibrated * 8.0; }
  return bitcast<f32>(calibratedBits + CALIBRATION_EXPONENT_SHIFT);
}

// Return the rounded total and its remainder, or a negative total if it exceeds the limit.
fn addInundationDuration(previous: f32, interval: f32, remainder: f32) -> vec2<f32> {
  var sum = MAXIMUM_FINITE;
  var carry: f32;
  if (canAddInundationValues(previous, interval)) {
    sum = previous + interval;
    carry = remainder + getInundationAdditionError(previous, interval, sum);
  } else {
    // Use the finite limit as the base when the uncorrected sum exceeds it. A negative
    // remainder can still bring the true total within range.
    let headroom = MAXIMUM_FINITE - max(previous, interval);
    let smaller = min(previous, interval);
    let excess = smaller - headroom;
    carry = (remainder + excess) + getInundationAdditionError(smaller, -headroom, excess);
  }
  if (!canAddInundationValues(sum, carry)) { return vec2<f32>(-1.0, 0.0); }
  let next = sum + carry;
  return vec2<f32>(next, getInundationAdditionError(sum, carry, next));
}
`;

function getBandSample(name: InundationInputName, band: GPURasterBufferBand<'float32'>): string {
  const validityName = `${name}Validity`;
  const maskCheck = band.validity ? ` || ${validityName}[${validityName}Offset + cell] == 0u` : '';
  const sentinelCheck =
    band.noDataValue !== undefined && Number.isFinite(band.noDataValue)
      ? ` || raw == ${getWGSLFloatLiteral(band.noDataValue)}`
      : '';
  const scale = Math.fround(band.scale ?? 1);
  const offset = Math.fround(band.offset ?? 0);
  const calibration =
    scale === 1 && offset === 0
      ? 'return raw;'
      : /* wgsl */ `
  let scale = ${getWGSLFloatLiteral(scale)};
  let offset = ${getWGSLFloatLiteral(offset)};
  return calibrateInundationValue(raw, scale, offset);`;
  return /* wgsl */ `
fn read_${name}(cell: u32) -> f32 {
  let raw = ${name}Values[${name}ValuesOffset + cell];
  if (!isFiniteValue(raw)${maskCheck}${sentinelCheck}) { return -1.0; }
  ${calibration}
}
`;
}

export function getInundationRecordDeclarations(
  depth: GPURasterBufferBand<'float32'>,
  velocityMagnitude: GPURasterBufferBand<'float32'>
): string {
  return (
    INUNDATION_RECORD_DECLARATIONS +
    getBandSample('depth', depth) +
    getBandSample('velocityMagnitude', velocityMagnitude)
  );
}

export function getInundationRecordBody(): string {
  const parameterWord = INUNDATION_RECORD_PARAMETER_WORD;
  const valid = GPU_RASTER_INUNDATION_RECORD_VALIDITY;
  return /* wgsl */ `
  let validityIndex = validityOffset + index;
  validity[validityIndex] = 0u;
  let stepIndex = parameters[parametersOffset + ${parameterWord.stepIndex}u];
  let timeStepSeconds = bitcast<f32>(parameters[parametersOffset + ${parameterWord.timeStepSeconds}u]);
  let wetDepthThreshold = bitcast<f32>(parameters[parametersOffset + ${parameterWord.wetDepthThreshold}u]);
  let durationDepthThreshold = bitcast<f32>(parameters[parametersOffset + ${parameterWord.durationDepthThreshold}u]);
  let debrisFactor = bitcast<f32>(parameters[parametersOffset + ${parameterWord.debrisFactor}u]);
  if (stepIndex == ${NEVER_ARRIVED} ||
      !isFiniteValue(timeStepSeconds) || timeStepSeconds < ${MINIMUM_TIME_STEP} ||
      !isFiniteValue(wetDepthThreshold) || wetDepthThreshold < 0.0 ||
      !isFiniteValue(durationDepthThreshold) || durationDepthThreshold < 0.0 ||
      !isFiniteValue(debrisFactor) || debrisFactor < 0.0 || debrisFactor > 1.0) { return; }

  let depth = read_depth(index);
  if (depth < 0.0) { return; }
  let maximumDepthIndex = ${getPlaneIndex('maximumDepth')};
  let firstArrivalStepIndex = ${getPlaneIndex('firstArrivalStep')};
  statistics[maximumDepthIndex] = max(statistics[maximumDepthIndex], depth);
  if (depth > wetDepthThreshold && steps[firstArrivalStepIndex] == ${NEVER_ARRIVED}) {
    steps[firstArrivalStepIndex] = stepIndex;
  }
  var accepted = ${valid.depth}u;
  if (depth <= durationDepthThreshold) {
    accepted |= ${valid.duration}u;
  } else {
    let durationStepsIndex = ${getPlaneIndex('durationSteps')};
    let durationSecondsIndex = ${getPlaneIndex('durationSeconds')};
    let durationRemainderIndex = ${getPlaneIndex('durationRemainder')};
    let count = steps[durationStepsIndex];
    if (count < MAXIMUM_DURATION_STEPS) {
      let next = addInundationDuration(
        statistics[durationSecondsIndex], timeStepSeconds, statistics[durationRemainderIndex]
      );
      if (next.x >= 0.0) {
        steps[durationStepsIndex] = count + 1u;
        statistics[durationSecondsIndex] = next.x;
        statistics[durationRemainderIndex] = next.y;
        accepted |= ${valid.duration}u;
      }
    }
  }

  let velocityMagnitude = read_velocityMagnitude(index);
  if (velocityMagnitude >= 0.0) {
    let speed = select(0.0, velocityMagnitude, depth > 0.0);
    let peakSpeedIndex = ${getPlaneIndex('peakSpeed')};
    statistics[peakSpeedIndex] = max(statistics[peakSpeedIndex], speed);
    accepted |= ${valid.peakSpeed}u;

    let momentumFlux = getInundationProduct(depth, speed, speed);
    if (momentumFlux >= 0.0) {
      let peakMomentumFluxIndex = ${getPlaneIndex('peakMomentumFlux')};
      statistics[peakMomentumFluxIndex] = max(statistics[peakMomentumFluxIndex], momentumFlux);
      accepted |= ${valid.peakMomentumFlux}u;
    }

    // Expand depth * (speed + 0.5) so adding 0.5 to an extreme speed is unnecessary.
    let movingHazard = getInundationProduct(depth, speed, 1.0);
    let staticHazard = depth * 0.5;
    let debris = select(0.0, debrisFactor, depth > 0.0);
    if (movingHazard >= 0.0 && canAddInundationValues(movingHazard, staticHazard)) {
      let hazard = movingHazard + staticHazard;
      if (canAddInundationValues(hazard, debris)) {
        let peakHazardRatingIndex = ${getPlaneIndex('peakHazardRating')};
        statistics[peakHazardRatingIndex] = max(statistics[peakHazardRatingIndex], hazard + debris);
        accepted |= ${valid.peakHazardRating}u;
      }
    }
  }
  validity[validityIndex] = accepted;
  `;
}

export const INUNDATION_RECORD_RESET_BODY = /* wgsl */ `
  ${INUNDATION_RECORD_FLOAT_PLANES.map(plane => `statistics[${getPlaneIndex(plane)}] = 0.0;`).join('\n  ')}
  steps[${getPlaneIndex('firstArrivalStep')}] = ${NEVER_ARRIVED};
  steps[${getPlaneIndex('durationSteps')}] = 0u;
  validity[validityOffset + index] = 0u;
`;
