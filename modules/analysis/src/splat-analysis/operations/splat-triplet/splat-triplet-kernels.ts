// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {SPLAT_COVARIANCE_WGSL} from '../splat-covariance-wgsl';
import {SPLAT_FRAME_DYADIC_WGSL} from '../splat-frame-dyadic-wgsl';
import {
  SPLAT_TRIPLET_MAXIMUM_EDGE_EXPONENT,
  SPLAT_TRIPLET_MINIMUM_EDGE_EXPONENT,
  SPLAT_TRIPLET_MINIMUM_SINE_EXPONENT
} from './splat-triplet-limits';

/** Reads three scalar words from a packed float32x3 column. */
function readTripletVector(binding: string, offset: string): string {
  return `vec3f(${binding}[${offset}], ${binding}[${offset} + 1u], ${binding}[${offset} + 2u])`;
}

/** Writes three scalar words without WGSL array<vec3f>'s 16-byte stride. */
function writeTripletVector(binding: string, offset: string, value: string): string {
  return `${binding}[${offset}] = ${value}.x;
${binding}[${offset} + 1u] = ${value}.y;
${binding}[${offset} + 2u] = ${value}.z;`;
}

const SPLAT_TRIPLET_PLANE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

const SPLAT_TRIPLET_INVALID: u32 = 0u;
const SPLAT_TRIPLET_DEGENERATE: u32 = 1u;
const SPLAT_TRIPLET_VALID: u32 = 2u;
const SPLAT_TRIPLET_MINIMUM_EDGE: f32 = 0x1p${SPLAT_TRIPLET_MINIMUM_EDGE_EXPONENT}f;
const SPLAT_TRIPLET_MAXIMUM_EDGE: f32 = 0x1p${SPLAT_TRIPLET_MAXIMUM_EDGE_EXPONENT}f;
const SPLAT_TRIPLET_MINIMUM_SINE_SQUARED: f32 = 0x1p${2 * SPLAT_TRIPLET_MINIMUM_SINE_EXPONENT}f;

struct SplatTripletPlane {
  normal: vec3f,
  code: u32,
}

fn isSplatTripletFinitePoint(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getMaximumSplatTripletComponent(edge: vec3f) -> f32 {
  let magnitude = abs(edge);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getSplatTripletPlane(firstEdge: vec3f, secondEdge: vec3f) -> SplatTripletPlane {
  if (!isSplatTripletFinitePoint(firstEdge) || !isSplatTripletFinitePoint(secondEdge)) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_INVALID);
  }
  let firstMaximum = getMaximumSplatTripletComponent(firstEdge);
  let secondMaximum = getMaximumSplatTripletComponent(secondEdge);
  if (firstMaximum == 0.0 || secondMaximum == 0.0) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_DEGENERATE);
  }
  if (min(firstMaximum, secondMaximum) < SPLAT_TRIPLET_MINIMUM_EDGE
      || max(firstMaximum, secondMaximum) > SPLAT_TRIPLET_MAXIMUM_EDGE) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_INVALID);
  }
  // Scale each edge independently so unequal lengths do not affect the angular test.
  let firstDirection = firstEdge / firstMaximum;
  let secondDirection = secondEdge / secondMaximum;
  let winding = cross(firstDirection, secondDirection);
  let windingSquared = dot(winding, winding);
  let lengthsSquared = dot(firstDirection, firstDirection) * dot(secondDirection, secondDirection);
  if (windingSquared <= SPLAT_TRIPLET_MINIMUM_SINE_SQUARED * lengthsSquared) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_DEGENERATE);
  }
  return SplatTripletPlane(winding * inverseSqrt(windingSquared), SPLAT_TRIPLET_VALID);
}
`;

export const SPLAT_TO_TRIPLET_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_TRIPLET_PLANE_WGSL}

fn isSplatTripletShapeValid(position: vec3f, scale: vec3f, rotation: vec4f) -> bool {
  let scaleWords = bitcast<vec3u>(scale);
  let scaleMagnitudes = scaleWords & vec3u(0x7fffffffu);
  let rotationMagnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  return isSplatTripletFinitePoint(position)
      && all(select(scaleWords, vec3u(0u), scaleMagnitudes == vec3u(0u)) < vec3u(0x7f800000u))
      && all(rotationMagnitudes < vec4u(0x7f800000u))
      && any(rotationMagnitudes != vec4u(0u));
}
`;

export function getSplatToTripletBody(hasMask: boolean): string {
  return /* wgsl */ `
let positionIndex = scenePositionsOffset + 3u * index;
let scaleIndex = sceneScalesOffset + 3u * index;
let rotationIndex = sceneRotationsOffset + 4u * index;
let pointsIndex = outputPositionsOffset + 9u * index;
var centre = vec3f(0.0);
var firstPoint = vec3f(0.0);
var secondPoint = vec3f(0.0);
var valid = false;
let included = ${hasMask ? 'sceneMask[sceneMaskOffset + index] != 0u' : 'true'};
if (included) {
  let position = ${readTripletVector('scenePositions', 'positionIndex')};
  let scale = ${readTripletVector('sceneScales', 'scaleIndex')};
  let rotation = vec4f(sceneRotations[rotationIndex], sceneRotations[rotationIndex + 1u],
    sceneRotations[rotationIndex + 2u], sceneRotations[rotationIndex + 3u]);
  if (isSplatTripletShapeValid(position, scale, rotation)) {
    let scaleWords = bitcast<vec3u>(scale) & vec3u(0x7fffffffu);
    // The first minimum wins ties. Choosing the remaining axes in cyclic order
    // makes their cross product point along the omitted rotation column.
    var firstAxis = 0u;
    var secondAxis = 1u;
    if (scaleWords.x <= scaleWords.y && scaleWords.x <= scaleWords.z) {
      firstAxis = 1u;
      secondAxis = 2u;
    } else if (scaleWords.y <= scaleWords.z) {
      firstAxis = 2u;
      secondAxis = 0u;
    }
    let axes = getSplatRotationMatrix(rotation);
    let candidateFirst = position + scale[firstAxis] * axes[firstAxis];
    let candidateSecond = position + scale[secondAxis] * axes[secondAxis];
    let centreWords = bitcast<vec3u>(position);
    if (isSplatTripletFinitePoint(candidateFirst) && isSplatTripletFinitePoint(candidateSecond)
        && any(bitcast<vec3u>(candidateFirst) != centreWords)
        && any(bitcast<vec3u>(candidateSecond) != centreWords)) {
      // Check triangle usability at float32 precision, including collapse at a distant origin.
      let plane = getSplatTripletPlane(candidateFirst - position, candidateSecond - position);
      valid = plane.code == SPLAT_TRIPLET_VALID;
      if (valid) {
        centre = position;
        firstPoint = candidateFirst;
        secondPoint = candidateSecond;
      }
    }
  }
}
invalidRows[invalidRowsOffset + index] = u32(included && !valid);
outputValidity[outputValidityOffset + index] = u32(valid);
${writeTripletVector('outputPositions', 'pointsIndex', 'centre')}
${writeTripletVector('outputPositions', '(pointsIndex + 3u)', 'firstPoint')}
${writeTripletVector('outputPositions', '(pointsIndex + 6u)', 'secondPoint')}`;
}

export const SPLAT_FROM_TRIPLET_WGSL = /* wgsl */ `
${SPLAT_TRIPLET_PLANE_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}

fn negateTripletTerm(term: FrameDyadic) -> FrameDyadic {
  return FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}

fn getTripletMinor(first: f32, offDiagonal: f32, second: f32) -> FrameDyadic {
  // Nearby products fit exactly in the alignment window. If one product is too small
  // to survive alignment, the other is dominant and determines the sign.
  return sumFrameTerms(getFrameProduct(first, second),
    negateTripletTerm(getFrameProduct(offDiagonal, offDiagonal)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}

fn getTripletProduct3(first: f32, second: f32, third: f32) -> FrameDyadic {
  let parts = getFrameFloatParts(third);
  var product = getFrameScaledProduct(first, second, vec2u(0u, parts.mantissa), parts.exponent);
  product.negative ^= parts.negative;
  return product;
}

fn isTripletDeterminantNonnegative(first: vec3f, second: vec3f) -> bool {
  let diagonal = getTripletProduct3(first.x, second.x, second.z);
  var mixed = getTripletProduct3(first.y, first.z, second.y);
  mixed.exponent += 1;
  let firstSquare = negateTripletTerm(getTripletProduct3(first.x, second.y, second.y));
  let secondSquare = negateTripletTerm(getTripletProduct3(second.x, first.z, first.z));
  let thirdSquare = negateTripletTerm(getTripletProduct3(second.z, first.y, first.y));
  let determinant = sumFrameTerms(diagonal, mixed, firstSquare, secondSquare, thirdSquare);
  if (determinant.negative != 0u) { return false; }
  let commonExponent = max(max(diagonal.exponent, mixed.exponent),
    max(firstSquare.exponent, max(secondSquare.exponent, thirdSquare.exponent)));
  // Alignment can discard less than five units at the common exponent. A nonnegative sum
  // with at least eight such units has a certified sign. FrameDyadic's leading bit is 120.
  if (determinant.words.x != 0u && determinant.exponent >= commonExponent - 117) {
    return true;
  }
  let terms = array<FrameDyadic, 5>(diagonal, mixed, firstSquare, secondSquare, thirdSquare);
  for (var termIndex = 0u; termIndex < 5u; termIndex++) {
    let term = terms[termIndex];
    let shift = u32(commonExponent - term.exponent);
    if (any(shiftFrameWordsLeft(shiftFrameWordsRight(term.words, shift), shift) != term.words)) {
      return false;
    }
  }
  return true;
}

fn isTripletCovarianceUsable(first: vec3f, second: vec3f) -> bool {
  if (!isSplatTripletFinitePoint(first) || !isSplatTripletFinitePoint(second)
      || min(first.x, min(second.x, second.z)) < 0.0) {
    return false;
  }
  let minorXY = getTripletMinor(first.x, first.y, second.x);
  let minorXZ = getTripletMinor(first.x, first.z, second.z);
  let minorYZ = getTripletMinor(second.x, second.y, second.z);
  // PSD requires nonnegative principal minors. A strictly positive 2x2 minor
  // additionally certifies that the packed covariance retains a second variance.
  return (minorXY.negative | minorXZ.negative | minorYZ.negative) == 0u
    && (minorXY.words.x | minorXZ.words.x | minorYZ.words.x) != 0u
    && isTripletDeterminantNonnegative(first, second);
}
`;

export function getSplatFromTripletBody(hasMask: boolean): string {
  return /* wgsl */ `
let pointsIndex = tripletPositionsOffset + 9u * index;
let positionIndex = outputPositionsOffset + 3u * index;
let covarianceIndex = outputCovarianceOffset + 6u * index;
let normalIndex = outputNormalsOffset + 3u * index;
var centre = vec3f(0.0);
var normal = vec3f(0.0);
var covarianceFirst = vec3u(0u);
var covarianceSecond = vec3u(0u);
var code = SPLAT_TRIPLET_INVALID;
let included = ${hasMask ? 'tripletMask[tripletMaskOffset + index] != 0u' : 'true'};
if (included) {
  let first = ${readTripletVector('tripletPositions', 'pointsIndex')};
  let second = ${readTripletVector('tripletPositions', '(pointsIndex + 3u)')};
  let third = ${readTripletVector('tripletPositions', '(pointsIndex + 6u)')};
  if (isSplatTripletFinitePoint(first) && isSplatTripletFinitePoint(second)
      && isSplatTripletFinitePoint(third)) {
    let firstEdge = second - first;
    let secondEdge = third - first;
    let plane = getSplatTripletPlane(firstEdge, secondEdge);
    code = plane.code;
    if (code == SPLAT_TRIPLET_VALID) {
      // GASP keeps the first edge and uses the perpendicular component of the second.
      // The double cross evaluates the projection without subtracting a parallel vector.
      let firstDirection = firstEdge / getMaximumSplatTripletComponent(firstEdge);
      let perpendicularEdge = cross(cross(firstDirection, secondEdge), firstDirection)
        / dot(firstDirection, firstDirection);
      let firstWords = bitcast<vec3u>(firstEdge.x * firstEdge
        + perpendicularEdge.x * perpendicularEdge);
      let secondWords = bitcast<vec3u>(vec3f(
        firstEdge.y * firstEdge.yz + perpendicularEdge.y * perpendicularEdge.yz,
        firstEdge.z * firstEdge.z + perpendicularEdge.z * perpendicularEdge.z));
      if (isTripletCovarianceUsable(bitcast<vec3f>(firstWords), bitcast<vec3f>(secondWords))) {
        centre = first;
        normal = plane.normal;
        covarianceFirst = firstWords;
        covarianceSecond = secondWords;
      } else {
        code = SPLAT_TRIPLET_INVALID;
      }
    } else if (code == SPLAT_TRIPLET_DEGENERATE) {
      centre = first;
    }
  }
}
invalidRows[invalidRowsOffset + index] = u32(included && code == SPLAT_TRIPLET_INVALID);
outputDegenerate[outputDegenerateOffset + index] = u32(code == SPLAT_TRIPLET_DEGENERATE);
outputValidity[outputValidityOffset + index] = u32(code == SPLAT_TRIPLET_VALID);
${writeTripletVector('outputPositions', 'positionIndex', 'centre')}
${writeTripletVector('outputNormals', 'normalIndex', 'normal')}
${writeTripletVector('outputCovariance', 'covarianceIndex', 'covarianceFirst')}
${writeTripletVector('outputCovariance', '(covarianceIndex + 3u)', 'covarianceSecond')}`;
}
