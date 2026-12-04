// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_CAMERA_LAYOUT} from '../../operations/splat-camera-layout';
import {SPLAT_FRAME_CAMERA_WGSL} from '../../operations/splat-frame-projection-wgsl';
import {
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE
} from '../splat-training-parameters';
import {
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH,
  PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE,
  PROJECTION_MAXIMUM_COVARIANCE_MAGNITUDE,
  PROJECTION_MAXIMUM_FOCAL_LENGTH,
  PROJECTION_MAXIMUM_POSITION_MAGNITUDE,
  PROJECTION_MINIMUM_DEPTH,
  PROJECTION_MAXIMUM_PULLBACK_EXPONENT,
  PROJECTION_ROTATION_GRAM_TOLERANCE
} from './splat-training-projection-parameters';

const literal = getWGSLFloatLiteral;

export const SPLAT_TRAINING_PROJECTION_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}

const TRAINING_WORDS: u32 = ${GPU_SPLAT_TRAINING_WEIGHT_LENGTH}u;
const COVARIANCE_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH}u;
const SCENE_GRADIENT_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH}u;
const CAMERA_GRADIENT_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH}u;
const CAMERA_ROW_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH + 1}u;
const MAXIMUM_POSITION_MAGNITUDE: f32 = ${literal(PROJECTION_MAXIMUM_POSITION_MAGNITUDE)};
const MAXIMUM_COVARIANCE_MAGNITUDE: f32 = ${literal(PROJECTION_MAXIMUM_COVARIANCE_MAGNITUDE)};
const MAXIMUM_MEAN_MAGNITUDE: f32 = ${literal(SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE)};
const MAXIMUM_LOG_DIAGONAL: f32 = ${literal(SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE)};
const ROTATION_TOLERANCE: f32 = ${literal(PROJECTION_ROTATION_GRAM_TOLERANCE)};

fn isProjectionFinite3(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getProjectionProduct3(first: f32, second: f32, third: f32) -> FrameDyadic {
  let parts = getFrameFloatParts(third);
  var product = getFrameScaledProduct(first, second, vec2u(0u, parts.mantissa), parts.exponent);
  product.negative ^= parts.negative;
  return product;
}

fn negateProjectionTerm(term: FrameDyadic) -> FrameDyadic {
  return FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}

struct ProjectionDyadicSum {
  value: FrameDyadic,
  resolved: bool,
}

fn sumProjectionTerms(terms: array<FrameDyadic, 9>) -> ProjectionDyadicSum {
  var exponent = FRAME_DYADIC_ZERO.exponent;
  for (var termIndex = 0u; termIndex < 9u; termIndex++) {
    if (terms[termIndex].words.x != 0u) { exponent = max(exponent, terms[termIndex].exponent); }
  }
  var sum = vec4u(0u);
  var discardedBits = false;
  for (var termIndex = 0u; termIndex < 9u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.x == 0u) { continue; }
    let shift = u32(exponent - term.exponent);
    let magnitude = shiftFrameWordsRight(term.words, shift);
    discardedBits = discardedBits || any(shiftFrameWordsLeft(magnitude, shift) != term.words);
    sum = addFrameWords(sum, select(magnitude, negateFrameWords(magnitude), term.negative != 0u));
  }
  let negative = (sum.x >> 31u) != 0u;
  let magnitude = select(sum, negateFrameWords(sum), negative);
  // Fewer than nine units can be discarded. If any were discarded, retain only results
  // with at least 34 leading bits so the sign is certified and the relative error is < 2^-30.
  let resolved = !discardedBits || getFrameLeadingBit(magnitude) >= 34;
  return ProjectionDyadicSum(normalizeFrameWords(magnitude, exponent, select(0u, 1u, negative)), resolved);
}

fn isProjectionPositive(sum: ProjectionDyadicSum) -> bool {
  return sum.resolved && sum.value.words.x != 0u && sum.value.negative == 0u;
}

fn isProjectionPositiveDefinite(first: vec3f, remaining: vec3f) -> bool {
  // Sylvester's criterion on the original float32 words, before a square root or division.
  if (!(first.x > 0.0)) { return false; }
  let leadingMinor = sumProjectionTerms(array<FrameDyadic, 9>(
    getFrameProduct(first.x, remaining.x), negateProjectionTerm(getFrameProduct(first.y, first.y)),
    FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO));
  if (!isProjectionPositive(leadingMinor)) { return false; }
  let determinant = sumProjectionTerms(array<FrameDyadic, 9>(
    getProjectionProduct3(first.x, remaining.x, remaining.z),
    getProjectionProduct3(first.y, first.z, remaining.y),
    getProjectionProduct3(first.y, first.z, remaining.y),
    negateProjectionTerm(getProjectionProduct3(first.x, remaining.y, remaining.y)),
    negateProjectionTerm(getProjectionProduct3(remaining.x, first.z, first.z)),
    negateProjectionTerm(getProjectionProduct3(remaining.z, first.y, first.y)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO));
  return isProjectionPositive(determinant);
}

fn contractProjectionCovariance(left: vec3f, covariance: mat3x3f, right: vec3f) -> f32 {
  let sum = sumProjectionTerms(array<FrameDyadic, 9>(
    getProjectionProduct3(left.x, covariance[0].x, right.x),
    getProjectionProduct3(left.x, covariance[1].x, right.y),
    getProjectionProduct3(left.x, covariance[2].x, right.z),
    getProjectionProduct3(left.y, covariance[0].y, right.x),
    getProjectionProduct3(left.y, covariance[1].y, right.y),
    getProjectionProduct3(left.y, covariance[2].y, right.z),
    getProjectionProduct3(left.z, covariance[0].z, right.x),
    getProjectionProduct3(left.z, covariance[1].z, right.y),
    getProjectionProduct3(left.z, covariance[2].z, right.z)));
  if (!sum.resolved) { return getNaN(); }
  return getFrameDyadicValue(sum.value);
}

fn getProjectionCovarianceAxis(covariance: mat3x3f, axis: vec3f) -> vec3f {
  let first = getFrameCameraCoordinate(covariance[0], axis, 0.0);
  let second = getFrameCameraCoordinate(covariance[1], axis, 0.0);
  let third = getFrameCameraCoordinate(covariance[2], axis, 0.0);
  return vec3f(first, second, third);
}

fn getProjectionResidualComponent(vertical: f32, horizontal: f32, slope: f32) -> f32 {
  let residual = sumFrameTerms(getFrameProduct(vertical, 1.0),
    negateProjectionTerm(getFrameProduct(horizontal, slope)), FRAME_DYADIC_ZERO,
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return getFrameDyadicValue(residual);
}

fn readProjectionCameraColumn(word: u32) -> vec3f {
  return vec3f(camera[cameraOffset + word], camera[cameraOffset + word + 1u],
    camera[cameraOffset + word + 2u]);
}

fn isProjectionRotation(rotation: mat3x3f) -> bool {
  let first = rotation[0];
  let second = rotation[1];
  let third = rotation[2];
  if (!isProjectionFinite3(first) || !isProjectionFinite3(second) || !isProjectionFinite3(third)) {
    return false;
  }
  return all(abs(vec3f(dot(first, first), dot(second, second), dot(third, third)) - vec3f(1.0))
      <= vec3f(ROTATION_TOLERANCE)) &&
    all(abs(vec3f(dot(first, second), dot(first, third), dot(second, third)))
      <= vec3f(ROTATION_TOLERANCE)) && dot(cross(first, second), third) > 0.0;
}

// Local temporaries only. The storage ABI uses scalar words, including the packed XYZ rows.
struct TrainingProjection {
  valid: bool,
  pixelMean: vec2f,
  // [log(Lxx), Lyx, log(Lyy)] for the unchanged projected training step.
  weightCovariance: vec3f,
  centre: vec3f,
  rotatedPosition: vec3f,
  rotation: mat3x3f,
  covariance: mat3x3f,
  ratio: vec2f,
  focalOverDepth: vec2f,
  cameraHorizontal: vec3f,
  cameraVertical: vec3f,
  worldHorizontal: vec3f,
  worldVertical: vec3f,
}

fn projectTrainingGaussian(rowIndex: u32) -> TrainingProjection {
  var result: TrainingProjection;
  let positionWord = positionsOffset + rowIndex * 3u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u],
    positions[positionWord + 2u]);
  let rotation = mat3x3f(readProjectionCameraColumn(0u), readProjectionCameraColumn(4u),
    readProjectionCameraColumn(8u));
  let translation = readProjectionCameraColumn(12u);
  let focalLength = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u],
    camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]);
  let principalPoint = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointX}u],
    camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointY}u]);
  let nearDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u];
  let farDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.far}u];
  if (!isProjectionFinite3(position) || !isProjectionFinite3(translation) ||
      any(abs(position) > vec3f(MAXIMUM_POSITION_MAGNITUDE)) ||
      any(abs(translation) > vec3f(MAXIMUM_POSITION_MAGNITUDE)) ||
      !isProjectionRotation(rotation) ||
      !all(vec4f(camera[cameraOffset + 3u], camera[cameraOffset + 7u], camera[cameraOffset + 11u],
        camera[cameraOffset + 15u]) == vec4f(0.0, 0.0, 0.0, 1.0)) ||
      !isFiniteValue(focalLength.x) || !isFiniteValue(focalLength.y) ||
      any(focalLength <= vec2f(0.0)) ||
      any(focalLength > vec2f(${literal(PROJECTION_MAXIMUM_FOCAL_LENGTH)})) ||
      !isFiniteValue(principalPoint.x) || !isFiniteValue(principalPoint.y) ||
      any(abs(principalPoint) > vec2f(MAXIMUM_MEAN_MAGNITUDE)) ||
      !isFiniteValue(nearDepth) || !isFiniteValue(farDepth) || nearDepth <= 0.0 ||
      farDepth <= nearDepth) {
    return result;
  }

  let centre = getSplatCameraSpacePoint(position, rotation, translation);
  if (!isProjectionFinite3(centre) || centre.z <= ${literal(PROJECTION_MINIMUM_DEPTH)} ||
      centre.z <= nearDepth || centre.z >= farDepth) {
    return result;
  }
  let pixelMean = vec2f(getSplatPerspectivePixelCoordinate(centre.x, focalLength.x, centre.z),
    getSplatPerspectivePixelCoordinate(centre.y, focalLength.y, centre.z)) + principalPoint;
  if (!isFiniteValue(pixelMean.x) || !isFiniteValue(pixelMean.y) ||
      any(abs(pixelMean) > vec2f(MAXIMUM_MEAN_MAGNITUDE))) {
    return result;
  }

  let covarianceWord = covariancesOffset + rowIndex * COVARIANCE_WORDS;
  let first = vec3f(covariances[covarianceWord], covariances[covarianceWord + 1u],
    covariances[covarianceWord + 2u]);
  let remaining = vec3f(covariances[covarianceWord + 3u], covariances[covarianceWord + 4u],
    covariances[covarianceWord + 5u]);
  if (!isProjectionFinite3(first) || !isProjectionFinite3(remaining) ||
      any(abs(first) > vec3f(MAXIMUM_COVARIANCE_MAGNITUDE)) ||
      any(abs(remaining) > vec3f(MAXIMUM_COVARIANCE_MAGNITUDE))) {
    return result;
  }
  if (!isProjectionPositiveDefinite(first, remaining)) { return result; }
  let covariance = mat3x3f(first, vec3f(first.y, remaining.xy), vec3f(first.z, remaining.yz));

  let ratio = centre.xy / centre.z;
  let focalOverDepth = focalLength / centre.z;
  let cameraHorizontal = focalOverDepth.x * vec3f(1.0, 0.0, -ratio.x);
  let cameraVertical = focalOverDepth.y * vec3f(0.0, 1.0, -ratio.y);
  let worldHorizontal = transpose(rotation) * cameraHorizontal;
  let worldVertical = transpose(rotation) * cameraVertical;
  let varianceX = contractProjectionCovariance(worldHorizontal, covariance, worldHorizontal);
  let covarianceXY = contractProjectionCovariance(worldHorizontal, covariance, worldVertical);
  if (!isFiniteValue(varianceX) || !isFiniteValue(covarianceXY) || varianceX <= 0.0) {
    return result;
  }
  let horizontalLength = sqrt(varianceX);
  let logDiagonalX = log(horizontalLength);
  if (!isFiniteValue(logDiagonalX) || abs(logDiagonalX) > MAXIMUM_LOG_DIAGONAL) { return result; }
  let skew = covarianceXY / horizontalLength;
  if (!isFiniteValue(skew) || abs(skew) > ${literal(SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE)}) { return result; }
  // The Schur complement is the variance of Y - (XY / XX) X. Contract that residual axis
  // against the original covariance, without subtracting separately rounded screen variances.
  let slope = covarianceXY / varianceX;
  let residualAxis = vec3f(
    getProjectionResidualComponent(worldVertical.x, worldHorizontal.x, slope),
    getProjectionResidualComponent(worldVertical.y, worldHorizontal.y, slope),
    getProjectionResidualComponent(worldVertical.z, worldHorizontal.z, slope));
  if (!isProjectionFinite3(residualAxis)) { return result; }
  let residualVariance = contractProjectionCovariance(residualAxis, covariance, residualAxis);
  if (!isFiniteValue(residualVariance) || residualVariance <= 0.0) { return result; }
  let logDiagonalY = log(sqrt(residualVariance));
  if (!isFiniteValue(logDiagonalY) || abs(logDiagonalY) > MAXIMUM_LOG_DIAGONAL) {
    return result;
  }

  result.valid = true;
  result.pixelMean = pixelMean;
  result.weightCovariance = vec3f(logDiagonalX, skew, logDiagonalY);
  result.centre = centre;
  result.rotatedPosition = getSplatCameraSpacePoint(position, rotation, vec3f(0.0));
  result.rotation = rotation;
  result.covariance = covariance;
  result.ratio = ratio;
  result.focalOverDepth = focalOverDepth;
  result.cameraHorizontal = cameraHorizontal;
  result.cameraVertical = cameraVertical;
  result.worldHorizontal = worldHorizontal;
  result.worldVertical = worldVertical;
  return result;
}`;

export const PROJECT_TRAINING_GAUSSIAN_BODY = /* wgsl */ `
  let projection = projectTrainingGaussian(index);
  let appearanceWord = appearanceOffset + 4u * index;
  let color = vec3f(appearance[appearanceWord], appearance[appearanceWord + 1u],
    appearance[appearanceWord + 2u]);
  let opacityLogit = appearance[appearanceWord + 3u];
  let valid = projection.valid && isProjectionFinite3(color) &&
    all(abs(color) <= vec3f(${literal(SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE)})) &&
    isFiniteValue(opacityLogit) && abs(opacityLogit) <= ${literal(SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE)};
  validity[validityOffset + index] = select(0u, 1u, valid);
  invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
  let outputWord = weightsOffset + TRAINING_WORDS * index;
  if (!valid) {
    depths[depthsOffset + index] = getNaN();
    for (var component = 0u; component < TRAINING_WORDS; component++) {
      weights[outputWord + component] = getNaN();
    }
    return;
  }
  depths[depthsOffset + index] = projection.centre.z;
  weights[outputWord] = color.x;
  weights[outputWord + 1u] = color.y;
  weights[outputWord + 2u] = color.z;
  weights[outputWord + 3u] = opacityLogit;
  weights[outputWord + 4u] = projection.pixelMean.x;
  weights[outputWord + 5u] = projection.pixelMean.y;
  weights[outputWord + 6u] = projection.weightCovariance.x;
  weights[outputWord + 7u] = projection.weightCovariance.y;
  weights[outputWord + 8u] = projection.weightCovariance.z;
`;

export const SPLAT_TRAINING_PROJECTION_ADJOINT_WGSL = /* wgsl */ `
${SPLAT_TRAINING_PROJECTION_WGSL}

struct TrainingProjectionAdjoint {
  scene: array<f32, SCENE_GRADIENT_WORDS>,
  cameraTerms: array<f32, CAMERA_GRADIENT_WORDS>,
}

fn getProjectionMagnitudeExponent(value: f32) -> i32 {
  // Upper exponent bound, clamped to zero so a shrinking factor cannot conceal an overflow
  // in an earlier multiplication. Inputs are finite, including the unweighted contractions.
  return max(0, i32((bitcast<u32>(abs(value)) >> 23u) & 255u) - 126);
}

fn fitsProjectionPullback(projection: TrainingProjection, cotangentMagnitude: f32,
    covarianceHorizontal: vec3f, covarianceVertical: vec3f) -> bool {
  let cotangentExponent = getProjectionMagnitudeExponent(cotangentMagnitude);
  let covarianceAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(covarianceHorizontal), getFrameLargestMagnitude(covarianceVertical)));
  let worldAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(projection.worldHorizontal), getFrameLargestMagnitude(projection.worldVertical)));
  let cameraAxisExponent = getProjectionMagnitudeExponent(max(
    getFrameLargestMagnitude(projection.cameraHorizontal), getFrameLargestMagnitude(projection.cameraVertical)));
  let ratioExponent = getProjectionMagnitudeExponent(max(abs(projection.ratio.x), abs(projection.ratio.y)));
  let scaleExponent = getProjectionMagnitudeExponent(max(projection.focalOverDepth.x, projection.focalOverDepth.y));
  let inverseDepthExponent = getProjectionMagnitudeExponent(1.0 / projection.centre.z);
  let positionExponent = getProjectionMagnitudeExponent(getFrameLargestMagnitude(projection.rotatedPosition));
  // Two covariance terms and the factor of two cost two bits. A rotation costs three
  // more bits, bounding its three entries of magnitude < 2 per output component.
  let cameraBar = covarianceAxisExponent + 5;
  let centreBar = max(cameraAxisExponent + 2,
    cameraBar + ratioExponent + scaleExponent + inverseDepthExponent + 4) + 1;
  let rotationBar = max(centreBar + positionExponent, cameraBar + cameraAxisExponent) + 3;
  let focalBar = max(ratioExponent, cameraBar + ratioExponent + inverseDepthExponent + 1) + 1;
  let bound = max(max(centreBar + 3, rotationBar), max(focalBar, 2 * worldAxisExponent + 4));
  return cotangentExponent + bound <= ${PROJECTION_MAXIMUM_PULLBACK_EXPONENT};
}

fn differentiateTrainingProjection(projection: TrainingProjection, meanAdjoint: vec2f,
    covarianceAdjoint: vec3f, depthAdjoint: f32, covarianceHorizontal: vec3f,
    covarianceVertical: vec3f) -> TrainingProjectionAdjoint {
  let horizontal = projection.worldHorizontal;
  let vertical = projection.worldVertical;
  // The input cotangent is for one symmetric screen XY entry, so it appears once in each row.
  let worldHorizontalAdjoint = covarianceAdjoint.x * (2.0 * covarianceHorizontal) +
    covarianceAdjoint.y * covarianceVertical;
  let worldVerticalAdjoint = covarianceAdjoint.y * covarianceHorizontal +
    covarianceAdjoint.z * (2.0 * covarianceVertical);
  let cameraHorizontalAdjoint = projection.rotation * worldHorizontalAdjoint;
  let cameraVerticalAdjoint = projection.rotation * worldVerticalAdjoint;
  let ratio = projection.ratio;
  let focalOverDepth = projection.focalOverDepth;
  let inverseDepth = 1.0 / projection.centre.z;
  // J = [[fx/z, 0, -fx*x/z²], [0, fy/z, -fy*y/z²]]. Vary both z powers in J's last column.
  let centreAdjoint = meanAdjoint.x * projection.cameraHorizontal +
    meanAdjoint.y * projection.cameraVertical + vec3f(0.0, 0.0, depthAdjoint) +
    inverseDepth * vec3f(
      -focalOverDepth.x * cameraHorizontalAdjoint.z,
      -focalOverDepth.y * cameraVerticalAdjoint.z,
      focalOverDepth.x * (-cameraHorizontalAdjoint.x + 2.0 * ratio.x * cameraHorizontalAdjoint.z) +
      focalOverDepth.y * (-cameraVerticalAdjoint.y + 2.0 * ratio.y * cameraVerticalAdjoint.z));
  let positionAdjoint = transpose(projection.rotation) * centreAdjoint;
  // For C = Cᵀ, a packed off-diagonal word varies both entries of the full matrix.
  let diagonalAdjoint = covarianceAdjoint.x * (horizontal * horizontal) +
    covarianceAdjoint.y * (horizontal * vertical) + covarianceAdjoint.z * (vertical * vertical);
  let crossAdjoint = covarianceAdjoint.x * (2.0 * horizontal.xxy * horizontal.yzz) +
    covarianceAdjoint.y * (horizontal.xxy * vertical.yzz + vertical.xxy * horizontal.yzz) +
    covarianceAdjoint.z * (2.0 * vertical.xxy * vertical.yzz);
  // dR = [dRotation]× R with additive translation held fixed in camera coordinates.
  let rotationAdjoint = cross(projection.rotatedPosition, centreAdjoint) +
    cross(cameraHorizontalAdjoint, projection.cameraHorizontal) +
    cross(cameraVerticalAdjoint, projection.cameraVertical);
  let focalAdjoint = meanAdjoint * ratio + inverseDepth * vec2f(
    cameraHorizontalAdjoint.x - ratio.x * cameraHorizontalAdjoint.z,
    cameraVerticalAdjoint.y - ratio.y * cameraVerticalAdjoint.z);
  return TrainingProjectionAdjoint(
    array<f32, SCENE_GRADIENT_WORDS>(positionAdjoint.x, positionAdjoint.y, positionAdjoint.z,
      diagonalAdjoint.x, crossAdjoint.x, crossAdjoint.y, diagonalAdjoint.y, crossAdjoint.z,
      diagonalAdjoint.z),
    array<f32, CAMERA_GRADIENT_WORDS>(rotationAdjoint.x, rotationAdjoint.y, rotationAdjoint.z,
      centreAdjoint.x, centreAdjoint.y, centreAdjoint.z, focalAdjoint.x, focalAdjoint.y,
      meanAdjoint.x, meanAdjoint.y));
}`;

export function getSplatTrainingProjectionAdjointBody(hasDepthAdjoints: boolean): string {
  return /* wgsl */ `
  let projection = projectTrainingGaussian(index);
  let inputWord = projectedGradientsOffset + TRAINING_WORDS * index;
  let meanAdjoint = vec2f(projectedGradients[inputWord + 4u], projectedGradients[inputWord + 5u]);
  let covarianceAdjoint = vec3f(projectedGradients[inputWord + 6u],
    projectedGradients[inputWord + 7u], projectedGradients[inputWord + 8u]);
  let depthAdjoint = ${hasDepthAdjoints ? 'depthAdjoints[depthAdjointsOffset + index]' : '0.0'};
  var adjoint: TrainingProjectionAdjoint;
  var valid = projection.valid && projectionValidity[projectionValidityOffset + index] != 0u &&
    isProjectionFinite3(vec3f(meanAdjoint, depthAdjoint)) &&
    isProjectionFinite3(covarianceAdjoint);
  if (valid) {
    let covarianceHorizontal = getProjectionCovarianceAxis(projection.covariance, projection.worldHorizontal);
    let covarianceVertical = getProjectionCovarianceAxis(projection.covariance, projection.worldVertical);
    let cotangentMagnitude = max(getFrameLargestMagnitude(vec3f(meanAdjoint, depthAdjoint)),
      getFrameLargestMagnitude(covarianceAdjoint));
    valid = isProjectionFinite3(covarianceHorizontal) && isProjectionFinite3(covarianceVertical) &&
      fitsProjectionPullback(projection, cotangentMagnitude, covarianceHorizontal, covarianceVertical);
    if (valid) {
      adjoint = differentiateTrainingProjection(projection, meanAdjoint, covarianceAdjoint, depthAdjoint,
        covarianceHorizontal, covarianceVertical);
    }
    for (var component = 0u; component < SCENE_GRADIENT_WORDS; component++) {
      valid = valid && isFiniteValue(adjoint.scene[component]);
    }
    for (var component = 0u; component < CAMERA_GRADIENT_WORDS; component++) {
      let value = adjoint.cameraTerms[component];
      valid = valid && isFiniteValue(value) &&
        abs(value) <= ${literal(PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE)};
    }
  }
  let sceneWord = gradientsOffset + SCENE_GRADIENT_WORDS * index;
  for (var component = 0u; component < SCENE_GRADIENT_WORDS; component++) {
    gradients[sceneWord + component] = select(getNaN(), adjoint.scene[component], valid);
  }
  let cameraWord = cameraPartialsOffset + CAMERA_ROW_WORDS * index;
  for (var component = 0u; component < CAMERA_GRADIENT_WORDS; component++) {
    cameraPartials[cameraWord + component] = select(0.0, adjoint.cameraTerms[component], valid);
  }
  cameraPartials[cameraWord + CAMERA_GRADIENT_WORDS] = select(1.0, 0.0, valid);
`;
}
