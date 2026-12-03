// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {GPUWeightedVoronoiFieldMetric} from './gpu-weighted-voronoi-field';

const SCALED_VORONOI_NORM_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}

// Decode subnormals using integer bits; frexp only guarantees its accuracy on zero or normal input.
fn getVoronoiFloatParts(bits: u32) -> PlanarDistanceValue {
  let fractionBits = bits & 0x7fffffu;
  let negative = (bits & 0x80000000u) != 0u;
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent == 0u) {
    let significand = f32(fractionBits);
    return getPlanarDistanceValue(select(significand, -significand, negative), -149i);
  }
  let significand = bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u);
  return PlanarDistanceValue(significand, i32(exponent) - 126i);
}

fn getVoronoiDifference(first: u32, second: u32) -> PlanarDistanceValue {
  return addPlanarDistanceValues(getVoronoiFloatParts(first), getVoronoiFloatParts(second ^ 0x80000000u));
}

fn getVoronoiDistance(cell: vec2<f32>, seedBits: vec2<u32>) -> PlanarDistanceValue {
  let cellBits = bitcast<vec2<u32>>(cell);
  return getPlanarDistanceVectorLength(PlanarDistanceVector(
    getVoronoiDifference(cellBits.x, seedBits.x), getVoronoiDifference(cellBits.y, seedBits.y)
  ));
}

fn getVoronoiBoundDistance(delta: vec2<f32>) -> PlanarDistanceValue {
  let bits = bitcast<vec2<u32>>(delta);
  return getPlanarDistanceVectorLength(PlanarDistanceVector(
    getVoronoiFloatParts(bits.x), getVoronoiFloatParts(bits.y)
  ));
}
`;

const MULTIPLICATIVE_SCORE_WGSL = /* wgsl */ `
${SCALED_VORONOI_NORM_WGSL}

const SCORE_EXPONENT_BIAS = 280i;

// Nonzero quotients have exponents in [-276, 192] for the admitted coordinate and weight ranges.
// Their full 23 fraction bits fit next to a biased nine-bit exponent. Zero sorts before every
// positive score, and NONE sorts after them all. Only the mantissas participate in division.
fn getVoronoiRatioKey(distance: PlanarDistanceValue, weight: PlanarDistanceValue) -> u32 {
  if (distance.significand <= 0.0) { return 0u; }
  let quotient = getPlanarDistanceValue(distance.significand / weight.significand,
    distance.exponent - weight.exponent);
  return (u32(quotient.exponent + SCORE_EXPONENT_BIAS) << 23u) |
    (bitcast<u32>(quotient.significand) & 0x7fffffu);
}

fn getScoreKey(cell: vec2<f32>, seed: Seed) -> u32 {
  return getVoronoiRatioKey(getVoronoiDistance(cell, seed.positionBits),
    getVoronoiFloatParts(seed.weightBits));
}

fn getScoreBoundKeys(nearDelta: vec2<f32>, farDelta: vec2<f32>, weightBits: u32) -> vec2<u32> {
  let nearDistance = getVoronoiBoundDistance(nearDelta);
  let farDistance = getVoronoiBoundDistance(farDelta);
  let relativeMargin = getPlanarDistanceValue(farDistance.significand, farDistance.exponent - 16i);
  // Apply the absolute margin before division so it covers even a flushed subnormal coordinate
  // difference whose quotient would be normal. 0.5 * 2^-123 = 2^-124.
  let margin = addPlanarDistanceValues(relativeMargin, PlanarDistanceValue(0.5, -123i));
  let weight = getVoronoiFloatParts(weightBits);
  return vec2<u32>(
    getVoronoiRatioKey(addPlanarDistanceValues(nearDistance, negatePlanarDistanceValue(margin)), weight),
    getVoronoiRatioKey(addPlanarDistanceValues(farDistance, margin), weight)
  );
}

fn getScoreOutputBits(key: u32) -> u32 {
  if (key == 0u) { return 0u; }
  let exponent = i32(key >> 23u) - SCORE_EXPONENT_BIAS;
  let fractionBits = key & 0x7fffffu;
  var valueBits = 0u;
  if (exponent > 128i) {
    valueBits = 0x7f800000u;
  } else if (exponent >= -125i) {
    valueBits = (u32(exponent + 126i) << 23u) | fractionBits;
  } else if (exponent >= -149i) {
    // Round the full significand to the subnormal bit lattice, ties to even.
    let shift = u32(-125i - exponent);
    let significandBits = 0x800000u | fractionBits;
    let roundedDown = significandBits >> shift;
    let remainder = significandBits & ((1u << shift) - 1u);
    let halfway = 1u << (shift - 1u);
    valueBits = roundedDown + select(0u, 1u, remainder > halfway ||
      (remainder == halfway && (roundedDown & 1u) != 0u));
  }
  return valueBits;
}
`;

const VORONOI_SQUARED_NORM_RESIDUAL_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

const VORONOI_CANCELLATION_TOLERANCE = 0.000244140625; // 2^-12.

fn getVoronoiDeltaError(cell: vec2<f32>, position: vec2<f32>, delta: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    getAdditionRoundingError(cell.x, -position.x, delta.x),
    getAdditionRoundingError(cell.y, -position.y, delta.y)
  );
}

fn getVoronoiSquareError(delta: f32, deltaError: f32, squared: f32) -> f32 {
  // Expand (delta + deltaError)^2 and recover the rounding of delta^2 separately.
  return getMultiplicationRoundingError(delta, delta, squared) +
    ((2.0 * delta) * deltaError + deltaError * deltaError);
}
`;

const POWER_SCORE_WGSL = /* wgsl */ `
${VORONOI_SQUARED_NORM_RESIDUAL_WGSL}

fn getVoronoiBaseDistance(delta: vec2<f32>) -> f32 {
  return dot(delta, delta);
}

fn getVoronoiScore(cell: vec2<f32>, seed: Seed, weight: f32) -> f32 {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let delta = cell - position;
  let columnSquared = delta.x * delta.x;
  let rowSquared = delta.y * delta.y;
  let squaredDistance = columnSquared + rowSquared;
  let score = squaredDistance - weight;
  if (weight <= 0.0 || abs(score) > squaredDistance * VORONOI_CANCELLATION_TOLERANCE) {
    return score;
  }
  // Here the score subtraction is exact by Sterbenz's lemma. Recover the terms lost in
  // the coordinate differences, squares and sum.
  let deltaError = getVoronoiDeltaError(cell, position, delta);
  let sumError = getAdditionRoundingError(columnSquared, rowSquared, squaredDistance);
  let productError = getVoronoiSquareError(delta.x, deltaError.x, columnSquared) +
    getVoronoiSquareError(delta.y, deltaError.y, rowSquared);
  if (bitcast<u32>(squaredDistance) == bitcast<u32>(weight)) { return sumError + productError; }
  return (score + sumError) + productError;
}
`;

const ADDITIVE_SCORE_WGSL = /* wgsl */ `
${SCALED_VORONOI_NORM_WGSL}
${VORONOI_SQUARED_NORM_RESIDUAL_WGSL}

fn getVoronoiBaseDistance(delta: vec2<f32>) -> f32 {
  return convertPlanarDistanceValue(getVoronoiBoundDistance(delta));
}

fn getVoronoiScore(cell: vec2<f32>, seed: Seed, weight: f32) -> f32 {
  let scaledDistance = getVoronoiDistance(cell, seed.positionBits);
  let distance = convertPlanarDistanceValue(scaledDistance);
  let score = distance - weight;
  if (weight <= 0.0 || distance == 0.0 || abs(score) > distance * VORONOI_CANCELLATION_TOLERANCE) {
    return score;
  }
  // Near cancellation use (d^2 - w^2) / (d + w). Scale the inputs by a common power of two
  // before squaring so the dominant squares and their rounding residuals stay in range.
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let delta = cell - position;
  let deltaError = getVoronoiDeltaError(cell, position, delta);
  let scalingExponent = -scaledDistance.exponent;
  let scaledDelta = ldexp(delta, vec2<i32>(scalingExponent));
  let scaledError = ldexp(deltaError, vec2<i32>(scalingExponent));
  let scaledWeight = ldexp(weight, scalingExponent);
  // Subtract the weight square from the larger square first. If they cancel, this
  // preserves the smaller square even when it could never change the rounded norm.
  let columnDominates = abs(scaledDelta.x) >= abs(scaledDelta.y);
  let major = select(scaledDelta.y, scaledDelta.x, columnDominates);
  let minor = select(scaledDelta.x, scaledDelta.y, columnDominates);
  let majorError = select(scaledError.y, scaledError.x, columnDominates);
  let minorError = select(scaledError.x, scaledError.y, columnDominates);
  let majorSquared = major * major;
  let minorSquared = minor * minor;
  let weightSquared = scaledWeight * scaledWeight;
  let difference = majorSquared - weightSquared;
  let numerator = difference + minorSquared;
  let sumError = getAdditionRoundingError(majorSquared, -weightSquared, difference) +
    getAdditionRoundingError(difference, minorSquared, numerator);
  let productError = (getVoronoiSquareError(major, majorError, majorSquared) -
    getMultiplicationRoundingError(scaledWeight, scaledWeight, weightSquared)) +
    getVoronoiSquareError(minor, minorError, minorSquared);
  let quotient = (numerator + (sumError + productError)) / (scaledDistance.significand + scaledWeight);
  return convertPlanarDistanceValue(getPlanarDistanceValue(quotient, scaledDistance.exponent));
}
`;

export function getVoronoiScoreWGSL(metric: GPUWeightedVoronoiFieldMetric): string {
  if (metric === 'multiplicative') return MULTIPLICATIVE_SCORE_WGSL;
  return /* wgsl */ `
${metric === 'power' ? POWER_SCORE_WGSL : ADDITIVE_SCORE_WGSL}
${GET_ORDERED_KEY_WGSL}
${DECODE_ORDERED_KEY_WGSL}

fn getScoreKey(cell: vec2<f32>, seed: Seed) -> u32 {
  let score = getVoronoiScore(cell, seed, bitcast<f32>(seed.weightBits));
  return getOrderedKey(select(score, 0.0, score == 0.0));
}

fn getScoreBoundKeys(nearDelta: vec2<f32>, farDelta: vec2<f32>, weightBits: u32) -> vec2<u32> {
  let weight = bitcast<f32>(weightBits);
  let upperBase = getVoronoiBaseDistance(farDelta);
  let lower = getVoronoiBaseDistance(nearDelta) - weight;
  let upper = upperBase - weight;
  let margin = max((upperBase + abs(weight)) * 0.0000152587890625, 0.000000059604644775390625);
  return vec2<u32>(getOrderedKey(lower - margin), getOrderedKey(upper + margin));
}

fn getScoreOutputBits(key: u32) -> u32 {
  return bitcast<u32>(decodeOrderedKey(key));
}
`;
}
