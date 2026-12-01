// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_FRAME_DYADIC_WGSL} from './splat-frame-dyadic-wgsl';

/** Image endpoint rule shared by projection and tile counting. @internal */
export const SPLAT_FRAME_ENDPOINT_WGSL = /* wgsl */ `
// For integer r, floor(m + r) = floor(m) + r. The integer route keeps
// fractional centres from rounding onto a tile or image boundary. Outside
// its safe sum range, a relevant endpoint requires near cancellation of two
// large floats, whose subtraction is exact (Sterbenz's lemma).
fn getFrameClippedEndpoint(mean: f32, signedRadius: f32, axisSize: u32) -> i32 {
  let upper = i32(axisSize);
  if (max(abs(mean), abs(signedRadius)) <= 0x1p29f) {
    return clamp(i32(floor(mean)) + i32(signedRadius), -1, upper);
  }
  if (mean >= 0.0 && signedRadius >= 0.0) { return upper; }
  if (mean <= 0.0 && signedRadius <= 0.0) { return -1; }
  return i32(clamp(floor(mean + signedRadius), -1.0, f32(axisSize)));
}`;

/**
 * Camera-space point and numerator-first perspective coordinate helpers. Includes the dyadic
 * and scaled-quotient declarations. Takes camera values as arguments and declares no bindings.
 *
 * @internal
 */
export const SPLAT_FRAME_CAMERA_WGSL = /* wgsl */ `
${SCALED_QUOTIENT_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}

fn getFrameLargestMagnitude(value: vec3f) -> f32 {
  return max(abs(value.x), max(abs(value.y), abs(value.z)));
}

fn getFrameCameraCoordinate(axis: vec3f, position: vec3f, translation: f32) -> f32 {
  let coordinate = dot(axis, position) + translation;
  let magnitude = max(getFrameLargestMagnitude(axis * position), abs(translation));
  if (magnitude > 0.0 && abs(coordinate) < magnitude * 0.125) {
    let resolved = sumFrameTerms(getFrameProduct(axis.x, position.x), getFrameProduct(axis.y, position.y),
      getFrameProduct(axis.z, position.z), getFrameProduct(translation, 1.0), FRAME_DYADIC_ZERO);
    return getFrameDyadicValue(resolved);
  }
  return coordinate;
}

// Transform one point with a column-major rotation and a translation in the destination frame.
fn getSplatCameraSpacePoint(position: vec3f, rotation: mat3x3f, translation: vec3f) -> vec3f {
  let axes = transpose(rotation);
  return vec3f(
    getFrameCameraCoordinate(axes[0], position, translation.x),
    getFrameCameraCoordinate(axes[1], position, translation.y),
    getFrameCameraCoordinate(axes[2], position, translation.z)
  );
}

// For finite inputs and positive normal depth, form the scaled numerator before division.
// Bounded mantissas preserve exact pixel edges without overflowing the numerator product.
fn getSplatPerspectivePixelCoordinate(coordinate: f32, focalLength: f32, depth: f32) -> f32 {
  let positionParts = frexp(coordinate);
  let focalParts = frexp(focalLength);
  return getScaledQuotient(positionParts.fract * focalParts.fract, depth, 1.0,
    positionParts.exp + focalParts.exp);
}
`;

/** Declarations for frame projection, using the shared quaternion and finite-value helpers. @internal */
export const SPLAT_FRAME_PROJECTION_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
${SPLAT_FRAME_ENDPOINT_WGSL}

const FRAME_MINIMUM_NORMAL_FLOAT: f32 = 1.17549435e-38;
const FRAME_MAXIMUM_FINITE_FLOAT: f32 = 0x1.fffffep127f;
// Screen this common well-conditioned case before evaluating the exact packed determinant.
const FRAME_CONIC_COMPARE_CORRELATION: f32 = 0.99;
const FRAME_PACKED_DETERMINANT_TOLERANCE: f32 = 1e-3;
const FRAME_PERSPECTIVE: u32 = 0u;
const FRAME_ORTHOGRAPHIC: u32 = 1u;
const FRAME_SLICE: u32 = 2u;
override FRAME_CAMERA_KIND: u32;
override FRAME_WIDTH: u32;
override FRAME_HEIGHT: u32;

fn isFrameFinite3(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}

fn readFrameCameraColumn(word: u32) -> vec3f {
  return vec3f(
    camera[cameraOffset + word],
    camera[cameraOffset + word + 1u],
    camera[cameraOffset + word + 2u]
  );
}

fn negateFrameDyadic(term: FrameDyadic) -> FrameDyadic {
  return FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}

fn getFrameRadiusDeficit(axis: vec3f, budget: FrameDyadic, scaleSquared: vec2u,
    exponent: i32, blurCost: FrameDyadic) -> FrameDyadic {
  return sumFrameTerms(budget, blurCost,
    negateFrameDyadic(getFrameScaledProduct(axis.x, axis.x, scaleSquared, exponent)),
    negateFrameDyadic(getFrameScaledProduct(axis.y, axis.y, scaleSquared, exponent)),
    negateFrameDyadic(getFrameScaledProduct(axis.z, axis.z, scaleSquared, exponent)));
}

fn exceedsFrameRadius(screenX: vec3f, screenY: vec3f, lowPass: f32, supportSigma: f32,
    radius: f32) -> bool {
  // The radius is sufficient iff radius² I - sigma² (FFᵀ + lowPass I) is positive
  // semidefinite. Preserve the signed diagonal gaps using integer products of the original
  // factors. This retains exact equality, including zero blur and a rounded support product.
  let parts = getFrameFloatParts(supportSigma);
  let scaleSquared = multiplyUint32Wide(parts.mantissa, parts.mantissa);
  let exponent = 2 * parts.exponent;
  let budget = getFrameProduct(radius, radius);
  let blurCost = negateFrameDyadic(getFrameScaledProduct(lowPass, 1.0, scaleSquared, exponent));
  let gapX = getFrameRadiusDeficit(screenX, budget, scaleSquared, exponent, blurCost);
  let gapY = getFrameRadiusDeficit(screenY, budget, scaleSquared, exponent, blurCost);
  if (gapX.negative != 0u || gapY.negative != 0u) { return true; }
  let crossTerm = sumFrameTerms(
    getFrameScaledProduct(screenX.x, screenY.x, scaleSquared, exponent),
    getFrameScaledProduct(screenX.y, screenY.y, scaleSquared, exponent),
    getFrameScaledProduct(screenX.z, screenY.z, scaleSquared, exponent),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  if (crossTerm.words.x == 0u) { return false; }
  if (gapX.words.x == 0u || gapY.words.x == 0u) { return true; }
  return frameSquareExceedsProduct(crossTerm, gapX, gapY);
}

fn getFrameSupportRadius(screenX: vec3f, screenY: vec3f, varianceScale: f32,
    lowPass: f32, supportSigma: f32) -> f32 {
  let normalizedX = screenX / varianceScale;
  let normalizedY = screenY / varianceScale;
  let varianceX = dot(normalizedX, normalizedX);
  let varianceY = dot(normalizedY, normalizedY);
  let covariance = dot(normalizedX, normalizedY);
  let halfDifference = (varianceX - varianceY) * 0.5;
  let majorVariance = (varianceX + varianceY) * 0.5
    + sqrt(halfDifference * halfDifference + covariance * covariance);
  let normalizedLowPass = getScaledQuotient(lowPass, varianceScale, varianceScale, 0);
  let relativeRadius = sqrt(majorVariance + normalizedLowPass) * supportSigma;
  if (!isSplatFinite(relativeRadius) ||
      (relativeRadius > 1.0 && varianceScale > FRAME_MAXIMUM_FINITE_FLOAT / relativeRadius)) {
    return 0.0; // Unresolved radius. Its caller publishes projection loss.
  }
  let unrounded = varianceScale * relativeRadius;
  let nearest = round(unrounded);
  if (nearest >= 1.0 && nearest < 0x1p24f && abs(nearest - unrounded) <= min(0.5, nearest * 0x1p-20f)) {
    return nearest + select(0.0, 1.0, exceedsFrameRadius(screenX, screenY, lowPass, supportSigma, nearest));
  }
  return ceil(unrounded);
}

fn getFrameCircularPlaneScale(scales: vec3u) -> u32 {
  if (scales.x == scales.y && scales.x > scales.z) { return scales.x; }
  if (scales.x == scales.z && scales.x > scales.y) { return scales.x; }
  if (scales.y == scales.z && scales.y > scales.x) { return scales.y; }
  return 0u;
}

fn isFrameCoordinateAxis(axis: vec3f) -> bool {
  let magnitudes = bitcast<vec3u>(axis) & vec3u(0x7fffffffu);
  let unit = magnitudes == vec3u(0x3f800000u);
  let components = select(vec3u(0u), vec3u(1u), unit);
  return all(unit | (magnitudes == vec3u(0u))) &&
    components.x + components.y + components.z == 1u;
}

fn isFrameExactCircularRadius(scale: f32, pixelScale: f32, supportSigma: f32, candidate: f32) -> bool {
  let plane = getFrameFloatParts(scale);
  let pixels = getFrameFloatParts(pixelScale);
  let projectedScale = multiplyUint32Wide(plane.mantissa, pixels.mantissa);
  let support = getFrameScaledProduct(supportSigma, 1.0, projectedScale, plane.exponent + pixels.exponent);
  let candidateWords = getFrameProduct(candidate, 1.0);
  return support.exponent == candidateWords.exponent && all(support.words == candidateWords.words);
}

fn framePackedConicIsAccurate(conic: vec3f, determinant: f32, scaleX: f32, scaleY: f32) -> bool {
  let correlation = getScaledQuotient(abs(conic.y), sqrt(conic.x), sqrt(conic.z), 0);
  if (correlation < FRAME_CONIC_COMPARE_CORRELATION) { return true; }
  let packed = sumFrameTerms(getFrameProduct(conic.x, conic.z),
    negateFrameDyadic(getFrameProduct(conic.y, conic.y)), FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  if (packed.negative != 0u || packed.words.x == 0u) { return false; }
  // The exact determinant of the stored conic should match 1 / det(pixel covariance).
  // The well-resolved strong eigenvalue tracks its stored coefficients. The determinant
  // ratio consequently checks the precision retained in the weak eigenvalue.
  let first = frexp(scaleX);
  let second = frexp(scaleY);
  let factored = frexp(determinant);
  let scale = first.fract * second.fract;
  let ratioExponent = packed.exponent + 121 + factored.exp + 2 * (first.exp + second.exp);
  if (ratioExponent < 0 || ratioExponent > 8) { return false; }
  let ratio = ldexp(getFrameDyadicFraction(packed) * factored.fract * scale * scale, ratioExponent);
  return isSplatFinite(ratio) && abs(ratio - 1.0) <= FRAME_PACKED_DETERMINANT_TOLERANCE;
}

struct SplatFrameProjection {
  mean: vec2f,
  depth: f32,
  conic: vec3f,
  amplitude: f32,
  radius: f32,
  unresolvedConic: bool,
}

fn projectFrameGaussian(
  position: vec3f, scales: vec3f, rotation: vec4f, opacity: f32,
  lowPassVariance: f32, supportSigma: f32
) -> SplatFrameProjection {
  var result: SplatFrameProjection;
  let cameraRotation = mat3x3f(
    readFrameCameraColumn(0u), readFrameCameraColumn(4u), readFrameCameraColumn(8u)
  );
  let translation = readFrameCameraColumn(12u);
  let centre = getSplatCameraSpacePoint(position, cameraRotation, translation);
  let pixelScale = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]);
  let principal = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointY}u]);
  if (!isSplatFinite(pixelScale.x) || !isSplatFinite(pixelScale.y) ||
      any(pixelScale <= vec2f(0.0))) {
    result.unresolvedConic = true;
    return result;
  }
  if (!isFrameFinite3(centre)) {
    result.unresolvedConic = true;
    return result;
  }
  if (FRAME_CAMERA_KIND == FRAME_ORTHOGRAPHIC && camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.hasNadirBottomElevation}u] == 1.0) {
    // Nadir stores the scene elevation bounds separately from the rounded camera depth.
    let topElevation = translation.z;
    let bottomElevation = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.nadirBottomElevation}u];
    if (!isSplatFinite(bottomElevation) || bottomElevation >= topElevation ||
        position.z < bottomElevation || position.z > topElevation) {
      return result;
    }
  } else if (FRAME_CAMERA_KIND != FRAME_SLICE) {
    let nearDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.near}u];
    let farDepth = camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.far}u];
    if (!isSplatFinite(nearDepth) || !isSplatFinite(farDepth) || nearDepth >= farDepth ||
        centre.z < nearDepth || centre.z > farDepth) {
      return result;
    }
  }

  // The columns are the camera-space Gaussian axes. The rows below are those of the
  // covariance factor W R diag(scales), whose Gram products give the camera covariance.
  // A sphere has the same covariance in every rigid frame. A rotation confined
  // to the plane of two equal scales also leaves the scene covariance invariant.
  // Skip the redundant rotation before rounding the factors for support tests.
  let scaleWords = bitcast<vec3u>(scales);
  let imaginaryWords = bitcast<vec3u>(rotation.yzw) & vec3u(0x7fffffffu);
  let preservesCovariance =
    (scaleWords.y == scaleWords.z && all(imaginaryWords.yz == vec2u(0u))) ||
    (scaleWords.x == scaleWords.z && all(imaginaryWords.xz == vec2u(0u))) ||
    (scaleWords.x == scaleWords.y && all(imaginaryWords.xy == vec2u(0u)));
  var axes = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  if (any(scaleWords != vec3u(scaleWords.x))) {
    axes = cameraRotation;
    if (!preservesCovariance) {
      axes = cameraRotation * getSplatRotationMatrix(rotation);
    }
  }
  let factorX = vec3f(axes[0].x, axes[1].x, axes[2].x) * scales;
  let factorY = vec3f(axes[0].y, axes[1].y, axes[2].y) * scales;
  let factorZ = vec3f(axes[0].z, axes[1].z, axes[2].z) * scales;
  var mean = centre.xy * pixelScale + principal;
  var screenX = factorX * pixelScale.x;
  var screenY = factorY * pixelScale.y;
  var amplitude = opacity;
  var lowPass = lowPassVariance;

  if (FRAME_CAMERA_KIND == FRAME_PERSPECTIVE) {
    // Positive normal depth is required for a finite reciprocal on devices that flush subnormals.
    if (centre.z < FRAME_MINIMUM_NORMAL_FLOAT) {
      result.unresolvedConic = true;
      return result;
    }
    let ratio = centre.xy / centre.z;
    mean = vec2f(
      getSplatPerspectivePixelCoordinate(centre.x, pixelScale.x, centre.z),
      getSplatPerspectivePixelCoordinate(centre.y, pixelScale.y, centre.z)
    ) + principal;
    let horizontal = factorX - ratio.x * factorZ;
    let vertical = factorY - ratio.y * factorZ;
    if (!isFrameFinite3(horizontal) || !isFrameFinite3(vertical)) {
      result.unresolvedConic = true;
      return result;
    }
    if (centre.z < 1.0 && max(pixelScale.x, pixelScale.y) >= FRAME_MAXIMUM_FINITE_FLOAT * centre.z) {
      // The Jacobian alone may overflow even when applying it to the factor is representable.
      screenX = vec3f(
        getSplatPerspectivePixelCoordinate(horizontal.x, pixelScale.x, centre.z),
        getSplatPerspectivePixelCoordinate(horizontal.y, pixelScale.x, centre.z),
        getSplatPerspectivePixelCoordinate(horizontal.z, pixelScale.x, centre.z)
      );
      screenY = vec3f(
        getSplatPerspectivePixelCoordinate(vertical.x, pixelScale.y, centre.z),
        getSplatPerspectivePixelCoordinate(vertical.y, pixelScale.y, centre.z),
        getSplatPerspectivePixelCoordinate(vertical.z, pixelScale.y, centre.z)
      );
    } else {
      let jacobian = pixelScale / centre.z;
      screenX = horizontal * jacobian.x;
      screenY = vertical * jacobian.y;
    }
  } else if (FRAME_CAMERA_KIND == FRAME_SLICE) {
    let depthScale = getFrameLargestMagnitude(factorZ);
    var scaledNormal: vec3f;
    var signedDistance: f32;
    if (depthScale >= FRAME_MINIMUM_NORMAL_FLOAT && isFrameFinite3(factorZ)) {
      scaledNormal = factorZ / depthScale;
      signedDistance = getScaledQuotient(centre.z, depthScale, length(scaledNormal), 0);
    } else {
      // Decode the source factors before multiplication can flush a subnormal depth scale.
      let first = getFrameProduct(axes[0].z, scales.x);
      let second = getFrameProduct(axes[1].z, scales.y);
      let third = getFrameProduct(axes[2].z, scales.z);
      let exponent = max(first.exponent, max(second.exponent, third.exponent));
      if (exponent == FRAME_DYADIC_ZERO.exponent) {
        result.unresolvedConic = true;
        return result;
      }
      scaledNormal = vec3f(getFrameAlignedFraction(first, exponent),
        getFrameAlignedFraction(second, exponent), getFrameAlignedFraction(third, exponent));
      if (centre.z != 0.0) {
        let depth = frexp(centre.z);
        signedDistance = ldexp(depth.fract / length(scaledNormal), depth.exp - exponent - 121);
      }
    }
    if (!isSplatFinite(signedDistance)) {
      result.unresolvedConic = true;
      return result;
    }
    let normal = scaledNormal / length(scaledNormal);

    // Conditioning on Z=0 shifts each mean by minus its covariance with Z times
    // centre.z / variance(Z). Cross products project the covariance factor onto
    // the orthogonal complement of factorZ, preserving the conditional Gram products.
    let shift = vec2f(dot(factorX, normal), dot(factorY, normal)) * signedDistance;
    mean = (centre.xy - shift) * pixelScale + principal;
    screenX = cross(factorX, normal) * pixelScale.x;
    screenY = cross(factorY, normal) * pixelScale.y;
    amplitude = opacity * exp(-0.5 * signedDistance * signedDistance);
    lowPass = 0.0;
  }

  if (!isSplatFinite(mean.x) || !isSplatFinite(mean.y) ||
      !isFrameFinite3(screenX) || !isFrameFinite3(screenY)) {
    result.unresolvedConic = true;
    return result;
  }
  // Test the support before inversion. An off-image projection cannot lose a contribution,
  // even when its conic cannot be encoded in the frame record.
  let blur = sqrt(lowPass);
  let scaleX = max(blur, getFrameLargestMagnitude(screenX));
  let scaleY = max(blur, getFrameLargestMagnitude(screenY));
  let varianceScale = max(scaleX, scaleY);
  if (varianceScale < FRAME_MINIMUM_NORMAL_FLOAT) {
    result.unresolvedConic = true;
    return result;
  }
  var radius = getFrameSupportRadius(screenX, screenY, varianceScale, lowPass, supportSigma);
  if (!isSplatFinite(radius) || radius <= 0.0) {
    result.unresolvedConic = true;
    return result;
  }
  if (FRAME_CAMERA_KIND == FRAME_ORTHOGRAPHIC && !preservesCovariance &&
      (bitcast<u32>(lowPass) & 0x7fffffffu) == 0u &&
      pixelScale.x == pixelScale.y && radius > 1.0 && radius <= 0x1p24f) {
    let planeScale = getFrameCircularPlaneScale(scaleWords);
    // The screen plane intersects the circle's major eigenspace. With square pixels,
    // that shared direction attains the 3D major variance and no direction exceeds it.
    // Certify an exact integer tie with the original words and an exact camera basis.
    // Rounded tangent factors can otherwise add one pixel to this support.
    let candidate = radius - 1.0;
    if (planeScale != 0u && isFrameCoordinateAxis(cameraRotation[0]) &&
        isFrameCoordinateAxis(cameraRotation[1]) && isFrameCoordinateAxis(cameraRotation[2]) &&
        isFrameExactCircularRadius(bitcast<f32>(planeScale), pixelScale.x, supportSigma, candidate)) {
      radius = candidate;
    }
  }
  if (getFrameClippedEndpoint(mean.x, radius, FRAME_WIDTH) < 0 ||
      getFrameClippedEndpoint(mean.y, radius, FRAME_HEIGHT) < 0 ||
      getFrameClippedEndpoint(mean.x, -radius, FRAME_WIDTH) >= i32(FRAME_WIDTH) ||
      getFrameClippedEndpoint(mean.y, -radius, FRAME_HEIGHT) >= i32(FRAME_HEIGHT)) {
    return result;
  }

  // Normalize each row independently. One shared scale would square away a small
  // but perfectly representable axis when the two rows differ greatly in length.
  if (min(scaleX, scaleY) < FRAME_MINIMUM_NORMAL_FLOAT) {
    result.unresolvedConic = true;
    return result;
  }
  let normalizedX = screenX / scaleX;
  let normalizedY = screenY / scaleY;
  let blurX = getScaledQuotient(lowPass, scaleX, scaleX, 0);
  let blurY = getScaledQuotient(lowPass, scaleY, scaleY, 0);
  let normX = dot(normalizedX, normalizedX);
  let normY = dot(normalizedY, normalizedY);
  let varianceX = normX + blurX;
  let varianceY = normY + blurY;
  let covariance = dot(normalizedX, normalizedY);
  // det(FFᵀ + lowPass I) = |X × Y|² + blurY |X|² + blurX |Y|² + blurX blurY
  // in the independently normalized coordinate system.
  let crossAxes = cross(normalizedX, normalizedY);
  let determinant = dot(crossAxes, crossAxes) + blurY * normX + blurX * (normY + blurY);
  if (!isSplatFinite(determinant) || determinant < FRAME_MINIMUM_NORMAL_FLOAT) {
    result.unresolvedConic = true;
    return result;
  }

  let inverseNormalized = vec3f(varianceY, -covariance, varianceX) / determinant;
  if (!isFrameFinite3(inverseNormalized)) {
    result.unresolvedConic = true;
    return result;
  }
  let conic = vec3f(
    getScaledQuotient(inverseNormalized.x, scaleX, scaleX, 0),
    getScaledQuotient(inverseNormalized.y, scaleX, scaleY, 0),
    getScaledQuotient(inverseNormalized.z, scaleY, scaleY, 0)
  );
  if (!isFrameFinite3(conic) || conic.x <= 0.0 || conic.z <= 0.0) {
    result.unresolvedConic = true;
    return result;
  }
  if (!framePackedConicIsAccurate(conic, determinant, scaleX, scaleY)) {
    result.unresolvedConic = true;
    return result;
  }
  return SplatFrameProjection(mean, centre.z, conic, amplitude, radius, false);
}
`;
