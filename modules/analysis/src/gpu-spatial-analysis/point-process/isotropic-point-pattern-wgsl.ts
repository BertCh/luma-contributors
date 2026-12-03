// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN,
  GPU_STUDY_WINDOW_SUMMARY
} from '../../analysis-core/contracts/study-window';
import {SPATIAL_DISTANCE_INTEGER_WGSL} from '../spatial-join/spatial-distance-compare-wgsl';

/** Pair cutoff, arc metric and two directed weights for inhomogeneous Ripley correction. @internal */
export const INHOMOGENEOUS_ISOTROPIC_PAIR_WGSL = /* wgsl */ `
${SPATIAL_DISTANCE_INTEGER_WGSL}

fn getIsotropicPairDistance(displacement: vec2f) -> f32 {
  let scale = max(abs(displacement.x), abs(displacement.y));
  if (scale == 0.0 || !isFiniteFloat(scale)) { return scale; }
  if (scale >= ${2 ** -60}f && scale <= ${2 ** 60}f) { return length(displacement); }
  return scale * length(displacement / scale);
}

fn isIsotropicPairWithinRadius(
  first: vec2f, second: vec2f, separation: f32, radius: f32
) -> bool {
  // The filter includes coordinate subtraction error. Restrict it to the normal
  // squared-distance range and decide ambiguous comparisons from the original words.
  let magnitude = max(max(abs(first), abs(second)), vec2f(radius));
  let scale = max(magnitude.x, magnitude.y);
  let error = scale * 0.000003814697265625;
  if (scale >= ${2 ** -50}f && scale <= ${2 ** 59}f &&
      isFiniteFloat(separation) && abs(separation - radius) > error) {
    return separation < radius;
  }
  let deltaX = spatialSubtract(spatialInteger(second.x), spatialInteger(first.x));
  let deltaY = spatialSubtract(spatialInteger(second.y), spatialInteger(first.y));
  let squaredDistance = spatialAdd(spatialMultiply(deltaX, deltaX), spatialMultiply(deltaY, deltaY));
  let exactRadius = spatialInteger(radius);
  return spatialCompareMagnitude(squaredDistance, spatialMultiply(exactRadius, exactRadius)) <= 0i;
}

fn getIsotropicPairWeight(
  first: vec2f, second: vec2f, separation: f32, firstIntensity: f32, secondIntensity: f32
) -> f32 {
  let flags = u32(studyWindowSummaryValue(${GPU_STUDY_WINDOW_SUMMARY.flags}u));
  if ((flags & ${GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN}u) != 0u ||
      !isFiniteFloat(separation)) { return -4.0; }
  // Distinct coincident events have full weight at distance zero.
  var firstFraction = 1.0;
  var secondFraction = 1.0;
  if (separation > 0.0) {
    firstFraction = getStudyWindowCircleFraction(first, separation);
    secondFraction = getStudyWindowCircleFraction(second, separation);
  }
  if (!(firstFraction > 0.0 && secondFraction > 0.0) ||
      !isFiniteFloat(firstFraction) || !isFiniteFloat(secondFraction)) { return -4.0; }
  // 1/f + 1/g = (1 + min(f,g) / max(f,g)) / min(f,g). Apply the area and both
  // intensities to this combined weight before restoring its float32 exponent.
  let minimumFraction = min(firstFraction, secondFraction);
  let numerator = 1.0 + minimumFraction / max(firstFraction, secondFraction);
  let areaParts = frexp(studyWindowSummaryValue(${GPU_STUDY_WINDOW_SUMMARY.area}u));
  let firstParts = frexp(firstIntensity);
  let secondParts = frexp(secondIntensity);
  let fractionParts = frexp(minimumFraction);
  let quotient = frexp(numerator /
    (areaParts.fract * firstParts.fract * secondParts.fract * fractionParts.fract));
  let exponent = quotient.exp - areaParts.exp - firstParts.exp - secondParts.exp - fractionParts.exp;
  // A normalized mantissa times 2^-148 can reach the smallest positive float32.
  if (exponent > 128i || exponent < -148i) { return -4.0; }
  let weight = ldexp(quotient.fract, exponent);
  return select(-4.0, weight, weight > 0.0 && isFiniteFloat(weight));
}
`;
