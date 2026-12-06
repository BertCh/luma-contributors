// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {VIEW_EXACT_SUM_WGSL} from './view-exact-sum-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  CROSS_VIEW_DEPTH_TOLERANCE_WORD,
  CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH,
  GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS,
  MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE,
  MAXIMUM_CROSS_VIEW_METRIC_MAGNITUDE,
  MAXIMUM_CROSS_VIEW_PROJECTED_OFFSET,
  MINIMUM_CROSS_VIEW_EPIPOLAR_NORMAL,
  MINIMUM_CROSS_VIEW_FOCAL_LENGTH,
  MINIMUM_CROSS_VIEW_PROJECTION_DEPTH
} from './cross-view-point-query-parameters';

const FIRST_INTRINSICS_OFFSET = 1;
const PINHOLE = GPU_PINHOLE_RECORD_LAYOUT;
const SECOND_INTRINSICS_OFFSET = FIRST_INTRINSICS_OFFSET + PINHOLE.wordCount;
const TOLERANCE_OFFSET = FIRST_INTRINSICS_OFFSET + CROSS_VIEW_DEPTH_TOLERANCE_WORD;
const TRANSFORM_OFFSET = 1 + CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH;
const METRIC_LIMIT = getWGSLFloatLiteral(MAXIMUM_CROSS_VIEW_METRIC_MAGNITUDE);
const PROJECTION_DEPTH_LIMIT = getWGSLFloatLiteral(MINIMUM_CROSS_VIEW_PROJECTION_DEPTH);
const PROJECTED_OFFSET_LIMIT = getWGSLFloatLiteral(MAXIMUM_CROSS_VIEW_PROJECTED_OFFSET);
const ROW_STATUS = GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS;

const FINITE_VECTOR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isFinitePixel(pixel: vec2f) -> bool {
  return isFiniteValue(pixel.x) && isFiniteValue(pixel.y);
}

fn isFinitePoint(point: vec3f) -> bool {
  return isFinitePixel(point.xy) && isFiniteValue(point.z);
}
`;

const PINHOLE_FIELDS_WGSL = /* wgsl */ `
fn getFocalLength(intrinsics: array<f32, ${PINHOLE.wordCount}>) -> vec2f {
  return vec2f(intrinsics[${PINHOLE.fx}], intrinsics[${PINHOLE.fy}]);
}

fn getPrincipalPoint(intrinsics: array<f32, ${PINHOLE.wordCount}>) -> vec2f {
  return vec2f(intrinsics[${PINHOLE.cx}], intrinsics[${PINHOLE.cy}]);
}
`;

export const CROSS_VIEW_PREPARE_DECLARATIONS = /* wgsl */ `
${FINITE_VECTOR_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${PINHOLE_FIELDS_WGSL}
${getGPUCameraRecordLoadWGSL('viewAToViewB', 'pose', 'loadViewAToViewB')}
${getGPUCameraRecordLoadWGSL('parameters', 'pinhole', 'loadIntrinsics')}

fn acceptsIntrinsics(focal: vec2f, principal: vec2f) -> bool {
  return isFinitePixel(focal) && isFinitePixel(principal) &&
    all(focal >= vec2f(${getWGSLFloatLiteral(MINIMUM_CROSS_VIEW_FOCAL_LENGTH)})) &&
    all(focal <= vec2f(${getWGSLFloatLiteral(MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE)})) &&
    all(abs(principal) <= vec2f(${getWGSLFloatLiteral(MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE)}));
}

${VALID_MATRIX_POSE_BASIS_WGSL}
fn acceptsRotation(rotation: mat3x3f) -> bool {
  return isFinitePoint(rotation[0]) && isFinitePoint(rotation[1]) && isFinitePoint(rotation[2]) &&
    poseConvertIsRigid(rotation);
}
`;

export function getCrossViewPrepareBody(hasPoseValidity: boolean): string {
  return /* wgsl */ `
  let pose = loadViewAToViewB(viewAToViewBOffset);
  let rotation = poseRecordRotation(pose);
  let translation = poseRecordTranslation(pose);
  let firstIntrinsics = loadIntrinsics(parametersOffset);
  let secondIntrinsics = loadIntrinsics(parametersOffset + ${PINHOLE.wordCount}u);
  let firstFocal = getFocalLength(firstIntrinsics);
  let firstPrincipal = getPrincipalPoint(firstIntrinsics);
  let secondFocal = getFocalLength(secondIntrinsics);
  let secondPrincipal = getPrincipalPoint(secondIntrinsics);
  let tolerance = parameters[parametersOffset + ${CROSS_VIEW_DEPTH_TOLERANCE_WORD}u];
  let accepted = ${hasPoseValidity ? 'poseValidity[poseValidityOffset] != 0u &&' : ''}
    acceptsIntrinsics(firstFocal, firstPrincipal) && acceptsIntrinsics(secondFocal, secondPrincipal) &&
    isFiniteValue(tolerance) && tolerance >= 0.0 && tolerance <= 1.0 &&
    isFinitePoint(translation) && all(abs(translation) <= vec3f(${METRIC_LIMIT})) &&
    acceptsRotation(rotation);

  complete[completeOffset] = select(0u, 1u, accepted);
  approximation[approximationOffset] = select(0u, 1u, accepted);
  if (!accepted) {
    calibration[calibrationOffset] = 0.0;
    return;
  }
  let unchangedAxes = translation.z == 0.0 &&
    all(rotation[0] == vec3f(1.0, 0.0, 0.0)) &&
    all(rotation[1] == vec3f(0.0, 1.0, 0.0)) &&
    all(rotation[2] == vec3f(0.0, 0.0, 1.0));
  let preserveColumn = unchangedAxes && translation.x == 0.0 &&
    firstFocal.x == secondFocal.x && firstPrincipal.x == secondPrincipal.x;
  let preserveRow = unchangedAxes && translation.y == 0.0 &&
    firstFocal.y == secondFocal.y && firstPrincipal.y == secondPrincipal.y;
  // Header word: 0 rejected, 1 general, 2 preserve column, 3 preserve row, 4 preserve both.
  calibration[calibrationOffset] = 1.0 + select(0.0, 1.0, preserveColumn) +
    select(0.0, 2.0, preserveRow);
  for (var word = 0u; word < ${CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH}u; word++) {
    calibration[calibrationOffset + ${FIRST_INTRINSICS_OFFSET}u + word] =
      parameters[parametersOffset + word];
  }
  for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
    calibration[calibrationOffset + ${TRANSFORM_OFFSET}u + word] = pose[word];
  }
`;
}

const PROJECTION_RECOVERY_WGSL = /* wgsl */ `
${VIEW_EXACT_SUM_WGSL}

// Test the centre or half-pixel in numerator units so a rounded coordinate
// only changes the sampling path if the calibrated coordinate is exactly there.
fn getExactRectifiedKnot(
  pixel: f32, firstFocal: f32, secondFocal: f32, firstPrincipal: f32, secondPrincipal: f32
) -> f32 {
  let ratio = secondFocal / firstFocal;
  let approximate = (pixel - firstPrincipal) * ratio + secondPrincipal;
  let nearbyKnot = round(2.0 * approximate) * 0.5;
  // Sixteen unit roundoffs cover the division and the three affine operations.
  let allowance = 0x1p-20 * ((abs(pixel) + abs(firstPrincipal)) * ratio + abs(secondPrincipal));
  if (abs(approximate - nearbyKnot) > allowance) { return getNaN(); }
  var sum: ViewExactSum;
  addViewExactProduct(&sum, pixel, secondFocal);
  addViewExactProduct(&sum, -firstPrincipal, secondFocal);
  addViewExactProduct(&sum, secondPrincipal, firstFocal);
  let numerator = getFrameDyadicValue(getViewExactSum(sum));
  let nearest = round(2.0 * (numerator / firstFocal)) * 0.5;
  addViewExactProduct(&sum, -nearest, firstFocal);
  return select(getNaN(), nearest, getViewExactSum(sum).words.x == 0u);
}

// Divide the translation/principal residual only after cancellation. An axial
// depth near the normal floor can make both numerator terms subnormal.
fn projectShallowTranslatedAxis(
  depth: f32, lateral: f32, focal: f32, principal: f32, rayOffset: f32
) -> f32 {
  let offset = sumFrameTerms(getFrameProduct(lateral, focal), getFrameProduct(depth, principal),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  if (offset.words.x == 0u) { return rayOffset; }
  let divisor = frexp(depth);
  let displacement = ldexp(getFrameDyadicFraction(offset) / divisor.fract,
    offset.exponent + 121 - divisor.exp);
  return displacement + rayOffset;
}
`;

const EPIPOLAR_LINE_WGSL = /* wgsl */ `
fn maximumComponentMagnitude(point: vec3f) -> f32 {
  return max(abs(point.x), max(abs(point.y), abs(point.z)));
}

// In B's camera frame the epipolar plane contains t (A's centre) and R * ray.
// K_B^-T maps its camera-frame normal to homogeneous B pixel-line coefficients.
fn getEpipolarLine(
  rotatedRay: vec3f, translation: vec3f, focal: vec2f, principal: vec2f
) -> vec3f {
  let baselineScale = maximumComponentMagnitude(translation);
  let missing = vec3f(getNaN());
  if (baselineScale < 0x1p-126) { return missing; }
  let normal = cross(translation / baselineScale, rotatedRay / maximumComponentMagnitude(rotatedRay));
  if (maximumComponentMagnitude(normal) < ${getWGSLFloatLiteral(MINIMUM_CROSS_VIEW_EPIPOLAR_NORMAL)}) {
    return missing;
  }
  let gradient = normal.xy / focal;
  let scale = max(abs(gradient.x), abs(gradient.y));
  if (scale < 0x1p-126) { return missing; }
  let scaledGradient = gradient / scale;
  let scaledConstant = normal.z / scale - dot(scaledGradient, principal);
  let line = vec3f(scaledGradient, scaledConstant) / length(scaledGradient);
  if (!isFinitePoint(line)) { return missing; }
  return line;
}
`;

export function getCrossViewQueryKernel(
  firstGrid: {width: number; height: number},
  secondGrid: {width: number; height: number},
  hasFirstValidity: boolean,
  hasSecondDepth: boolean,
  hasSecondValidity: boolean
): {declarations: string; constants: Record<string, number>; body: string} {
  const declarations = /* wgsl */ `
${GET_NAN_WGSL}
${FINITE_VECTOR_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${PINHOLE_FIELDS_WGSL}
${getGPUCameraRecordLoadWGSL('calibration', 'pinhole', 'loadIntrinsics')}
${getGPUCameraRecordLoadWGSL('calibration', 'pose', 'loadViewAToViewB')}
override FIRST_WIDTH: u32;
override FIRST_HEIGHT: u32;
override SECOND_WIDTH: u32;
override SECOND_HEIGHT: u32;

fn inImage(pixel: vec2f, width: u32, height: u32) -> bool {
  return all(pixel >= vec2f(-0.5)) &&
    all(pixel < vec2f(f32(width), f32(height)) - vec2f(0.5));
}

// Only called for in-image pixels. Split at floor before adding the tie step, so
// values one float32 ULP below a half-pixel do not round onto the wrong sample.
fn nearestDepthIndex(pixel: vec2f, width: u32) -> u32 {
  let lower = floor(pixel);
  let nearest = lower + select(vec2f(0.0), vec2f(1.0), pixel - lower >= vec2f(0.5));
  return u32(nearest.y) * width + u32(nearest.x);
}

fn acceptsDepth(depth: f32) -> bool {
  return isFiniteValue(depth) && depth > 0.0 && depth <= ${METRIC_LIMIT};
}
${PROJECTION_RECOVERY_WGSL}
${hasSecondDepth ? '' : EPIPOLAR_LINE_WGSL}
`;
  const secondDepthTest = /* wgsl */ `
  rowStatus[statusIndex] = ${ROW_STATUS.unavailable}u;
  let observedIndex = nearestDepthIndex(pixelB, SECOND_WIDTH);
  ${hasSecondValidity ? 'if (secondValidity[secondValidityOffset + observedIndex] == 0u) { return; }' : ''}
  let observedDepth = secondValues[secondValuesOffset + observedIndex];
  if (!acceptsDepth(observedDepth)) { return; }
  let tolerance = calibration[calibrationOffset + ${TOLERANCE_OFFSET}u];
  rowStatus[statusIndex] = select(
    ${ROW_STATUS.visible}u, ${ROW_STATUS.hidden}u,
    depthB - observedDepth > tolerance * observedDepth
  );
`;
  const body = /* wgsl */ `
  let pixelBase = pixelsOffset + index * 2u;
  let statusIndex = rowStatusOffset + index;
  pixels[pixelBase] = getNaN();
  pixels[pixelBase + 1u] = getNaN();
  rowStatus[statusIndex] = ${ROW_STATUS.invalidInput}u;
  ${
    hasSecondDepth
      ? ''
      : `
    let lineBase = epipolarLinesOffset + index * 3u;
    epipolarLines[lineBase] = getNaN();
    epipolarLines[lineBase + 1u] = getNaN();
    epipolarLines[lineBase + 2u] = getNaN();
  `
  }
  let frameMode = calibration[calibrationOffset];
  if (frameMode == 0.0) { return; }
  let queryBase = queryPixelsOffset + index * 2u;
  let pixelA = vec2f(queryPixels[queryBase], queryPixels[queryBase + 1u]);
  if (!isFinitePixel(pixelA)) { return; }
  if (!inImage(pixelA, FIRST_WIDTH, FIRST_HEIGHT)) {
    rowStatus[statusIndex] = ${ROW_STATUS.outsideImage}u;
    return;
  }

  let firstIntrinsics = loadIntrinsics(calibrationOffset + ${FIRST_INTRINSICS_OFFSET}u);
  let secondIntrinsics = loadIntrinsics(calibrationOffset + ${SECOND_INTRINSICS_OFFSET}u);
  let firstFocal = getFocalLength(firstIntrinsics);
  let firstPrincipal = getPrincipalPoint(firstIntrinsics);
  let secondFocal = getFocalLength(secondIntrinsics);
  let secondPrincipal = getPrincipalPoint(secondIntrinsics);
  let pose = loadViewAToViewB(calibrationOffset + ${TRANSFORM_OFFSET}u);
  let translation = poseRecordTranslation(pose);
  let rotation = poseRecordRotation(pose);
  let ray = unprojectPinhole(pixelA, 1.0, firstIntrinsics);
  let rotatedRay = rotation * ray;
  let sameAxes = translation.z == 0.0 &&
    all(rotation[0] == vec3f(1.0, 0.0, 0.0)) &&
    all(rotation[1] == vec3f(0.0, 1.0, 0.0)) &&
    all(rotation[2] == vec3f(0.0, 0.0, 1.0));
  var rectifiedKnots = vec2f(getNaN());
  if (frameMode == 2.0) { rectifiedKnots.x = pixelA.x; }
  if (frameMode == 3.0) { rectifiedKnots.y = pixelA.y; }
  if (sameAxes && frameMode != 4.0) {
    if (translation.x == 0.0 && frameMode != 2.0) {
      rectifiedKnots.x = getExactRectifiedKnot(pixelA.x, firstFocal.x, secondFocal.x,
        firstPrincipal.x, secondPrincipal.x);
    }
    if (translation.y == 0.0 && frameMode != 3.0) {
      rectifiedKnots.y = getExactRectifiedKnot(pixelA.y, firstFocal.y, secondFocal.y,
        firstPrincipal.y, secondPrincipal.y);
    }
  }

  ${
    hasSecondDepth
      ? ''
      : `
    var line = getEpipolarLine(rotatedRay, translation, secondFocal, secondPrincipal);
    // The preserved axis has the same pixel coordinate everywhere along this ray.
    // Use that exact intercept once the plane has passed the normal cutoff.
    if (isFinitePoint(line)) {
      if (isFiniteValue(rectifiedKnots.x) && line.y == 0.0 && line.z != -(line.x * rectifiedKnots.x)) {
        line.z = -(line.x * rectifiedKnots.x);
      }
      if (isFiniteValue(rectifiedKnots.y) && line.x == 0.0 && line.z != -(line.y * rectifiedKnots.y)) {
        line.z = -(line.y * rectifiedKnots.y);
      }
    }
    epipolarLines[lineBase] = line.x;
    epipolarLines[lineBase + 1u] = line.y;
    epipolarLines[lineBase + 2u] = line.z;
  `
  }

  rowStatus[statusIndex] = ${ROW_STATUS.unavailable}u;
  let depthIndex = nearestDepthIndex(pixelA, FIRST_WIDTH);
  ${hasFirstValidity ? 'if (firstValidity[firstValidityOffset + depthIndex] == 0u) { return; }' : ''}
  let depth = firstValues[firstValuesOffset + depthIndex];
  if (!acceptsDepth(depth)) { return; }
  // Preserve unchanged sample coordinates exactly, including half-texel neighbours.
  var pixelB = pixelA;
  var depthB = depth;
  if (frameMode != 4.0) {
    let pointB = rotatedRay * depth + translation;
    depthB = pointB.z;
    if (depthB <= 0.0) {
      rowStatus[statusIndex] = ${ROW_STATUS.outsideImage}u;
      return;
    }
    let numerator = secondFocal * pointB.xy;
    // Camera and depth limits keep the numerator below 2^127. Only Z < 1 can exceed the cap.
    // Multiply the cap by Z before division; this product is bounded and stays normal.
    if (depthB < ${PROJECTION_DEPTH_LIMIT} ||
        (depthB < 1.0 && any(abs(numerator) > vec2f(depthB * ${PROJECTED_OFFSET_LIMIT})))) {
      rowStatus[statusIndex] = ${ROW_STATUS.invalidInput}u;
      return;
    }
    // Divide the guarded focal-scaled numerator so the bound also covers the intermediate.
    let projectedOffset = numerator / depthB;
    var projected = projectedOffset + secondPrincipal;
    if (depth < 0x1p-100) {
      // When a lateral component underflows, scale the ray before multiplying by
      // depth. The positive normal depthB bounds depth/depthB here by 2^26.
      let underflow = vec2<bool>(
        abs(pointB.x) < 0x1p-126 && translation.x == 0.0 && rotatedRay.x != 0.0,
        abs(pointB.y) < 0x1p-126 && translation.y == 0.0 && rotatedRay.y != 0.0
      );
      let ratio = select(depth / depthB, 1.0, depth == depthB);
      var recovered = (secondFocal * rotatedRay.xy) * ratio;
      if (sameAxes) {
        recovered = select(recovered, pixelA - firstPrincipal, firstFocal == secondFocal);
      }
      projected = select(projected, recovered + secondPrincipal, underflow);
    }
    if (sameAxes && depth < 0x1p-100) {
      let rayOffset = select(secondFocal * rotatedRay.xy, pixelA - firstPrincipal,
        firstFocal == secondFocal);
      if (translation.x != 0.0) {
        projected.x = projectShallowTranslatedAxis(depth, translation.x, secondFocal.x,
          secondPrincipal.x, rayOffset.x);
      }
      if (translation.y != 0.0) {
        projected.y = projectShallowTranslatedAxis(depth, translation.y, secondFocal.y,
          secondPrincipal.y, rayOffset.y);
      }
    }
    pixelB = select(projected, rectifiedKnots, vec2<bool>(
      isFiniteValue(rectifiedKnots.x), isFiniteValue(rectifiedKnots.y)));
  }
  pixels[pixelBase] = pixelB.x;
  pixels[pixelBase + 1u] = pixelB.y;
  if (!inImage(pixelB, SECOND_WIDTH, SECOND_HEIGHT)) {
    rowStatus[statusIndex] = ${ROW_STATUS.outsideImage}u;
    return;
  }
  ${hasSecondDepth ? secondDepthTest : `rowStatus[statusIndex] = ${ROW_STATUS.predicted}u;`}
`;
  return {
    declarations,
    constants: {
      FIRST_WIDTH: firstGrid.width,
      FIRST_HEIGHT: firstGrid.height,
      SECOND_WIDTH: secondGrid.width,
      SECOND_HEIGHT: secondGrid.height
    },
    body
  };
}
