// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_PINHOLE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {VOXEL_PLANE_ARITHMETIC_WGSL} from '../../analysis-core/kernels/voxel-plane-arithmetic-wgsl';
import {
  DEPTH_REPROJECTION_MAXIMUM_AGE,
  DEPTH_REPROJECTION_MISSING_AGE,
  DEPTH_REPROJECTION_PIXEL_STATUS,
  DEPTH_REPROJECTION_THRESHOLD_INDEX,
  MAXIMUM_DEPTH_REPROJECTION_DEPTH,
  MAXIMUM_DEPTH_REPROJECTION_INTRINSIC,
  MINIMUM_DEPTH_REPROJECTION_DEPTH,
  MINIMUM_DEPTH_REPROJECTION_FOCAL_LENGTH
} from './depth-reprojection-parameters';

export const PROJECTED_WORDS = 2;
export const RESOLVED_WORDS = 3;
export const EDGE_WORDS = 3;
export const EDGE_WORKGROUP_SIZE = 64;
// Leave enough fractional precision to rasterize segments clipped to a 4096-pixel axis.
const MAXIMUM_PROJECTED_EDGE_COORDINATE = 2 ** 20;

const MISSING_DECLARATIONS = /* wgsl */ `
const NO_SOURCE = 0xffffffffu;
const EDGE_GAP = 0xfffffffeu;
`;

const STATUS_DECLARATIONS = /* wgsl */ `
const STATUS_VALID = ${DEPTH_REPROJECTION_PIXEL_STATUS.valid}u;
const STATUS_HOLE = ${DEPTH_REPROJECTION_PIXEL_STATUS.hole}u;
const STATUS_DISOCCLUSION = ${DEPTH_REPROJECTION_PIXEL_STATUS.disocclusion}u;
const STATUS_OUTSIDE = ${DEPTH_REPROJECTION_PIXEL_STATUS.outside}u;
const MISSING_AGE = ${DEPTH_REPROJECTION_MISSING_AGE}u;
`;

const OUTPUT_GRID_DECLARATIONS = /* wgsl */ `
override OUTPUT_WIDTH: u32;
override OUTPUT_HEIGHT: u32;
`;

const DEPTH_RANGE_WGSL = /* wgsl */ `
const MINIMUM_DEPTH: f32 = ${MINIMUM_DEPTH_REPROJECTION_DEPTH};
const MAXIMUM_DEPTH: f32 = ${MAXIMUM_DEPTH_REPROJECTION_DEPTH};
fn isUsableDepthKey(key: u32) -> bool {
  // Positive normal binary32 bit patterns are monotonically ordered as unsigned integers.
  return key >= bitcast<u32>(MINIMUM_DEPTH) && key <= bitcast<u32>(MAXIMUM_DEPTH);
}
`;

const CAMERA_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('previousToCurrent', 'pose', 'loadPreviousToCurrent')}
${getGPUCameraRecordLoadWGSL('parameters', 'pinhole', 'loadIntrinsics')}

struct CameraMapping {
  previousIntrinsics: array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>,
  currentIntrinsics: array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>,
  rotation: mat3x3f,
  translation: vec3f,
  threshold: f32,
}

fn focalLengthOf(intrinsics: array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>) -> vec2f {
  return vec2f(intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.fx}], intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.fy}]);
}

fn principalPointOf(intrinsics: array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>) -> vec2f {
  return vec2f(intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.cx}], intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.cy}]);
}

fn readCamera() -> CameraMapping {
  let pose = loadPreviousToCurrent(previousToCurrentOffset);
  return CameraMapping(
    loadIntrinsics(parametersOffset),
    loadIntrinsics(parametersOffset + ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u),
    poseRecordRotation(pose),
    poseRecordTranslation(pose),
    parameters[parametersOffset + ${DEPTH_REPROJECTION_THRESHOLD_INDEX}u]
  );
}

fn isFinitePair(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn isFiniteTriple(value: vec3f) -> bool {
  return isFinitePair(value.xy) && isFiniteValue(value.z);
}
`;

const FORWARD_WGSL = /* wgsl */ `
fn pointAlongRay(camera: CameraMapping, ray: vec3f, depth: f32) -> vec3f {
  return depth * ray + camera.translation;
}

fn transformedRay(camera: CameraMapping, pixel: vec2f) -> vec3f {
  return camera.rotation * unprojectPinhole(pixel, 1.0, camera.previousIntrinsics);
}
`;

const ROUND_CENTER_WGSL = /* wgsl */ `
fn roundCenter(value: f32) -> f32 {
  // Avoid rounding a value just below a half to an exact tie through value + 0.5.
  let lower = floor(value);
  return lower + select(0.0, 1.0, value - lower >= 0.5);
}
`;

export function getDepthReprojectionClearWGSL(
  hasApproximation: boolean,
  hasTransformValidity: boolean
) {
  return {
    declarations: /* wgsl */ `
${MISSING_DECLARATIONS}
${DEPTH_RANGE_WGSL}
${CAMERA_WGSL}
const MINIMUM_FOCAL: f32 = ${MINIMUM_DEPTH_REPROJECTION_FOCAL_LENGTH};
const MAXIMUM_INTRINSIC: f32 = ${MAXIMUM_DEPTH_REPROJECTION_INTRINSIC};

fn validFocal(focal: vec2f) -> bool {
  return isFinitePair(focal) && all(focal >= vec2f(MINIMUM_FOCAL)) &&
    all(focal <= vec2f(MAXIMUM_INTRINSIC));
}

fn validPrincipal(principal: vec2f) -> bool {
  return isFinitePair(principal) && all(abs(principal) <= vec2f(MAXIMUM_INTRINSIC));
}

fn validRotationColumn(column: vec3f) -> bool {
  // Check finite and bound each component before the products in the rigidity check.
  return isFiniteTriple(column) && all(abs(column) <= vec3f(2.0));
}

${VALID_MATRIX_POSE_BASIS_WGSL}

fn isProperRotation(rotation: mat3x3f) -> bool {
  if (!validRotationColumn(rotation[0]) || !validRotationColumn(rotation[1]) ||
      !validRotationColumn(rotation[2])) { return false; }
  return poseConvertIsRigid(rotation);
}

fn cameraMode() -> u32 {
  if (frameGap[frameGapOffset] == 0u) { return 0u; }
  ${
    hasTransformValidity
      ? `if (poseUsable[poseUsableOffset] != ${GPU_CAMERA_AVAILABILITY.available}u) { return 0u; }`
      : ''
  }
  let camera = readCamera();
  if (!validFocal(focalLengthOf(camera.previousIntrinsics)) ||
      !validFocal(focalLengthOf(camera.currentIntrinsics)) ||
      !validPrincipal(principalPointOf(camera.previousIntrinsics)) ||
      !validPrincipal(principalPointOf(camera.currentIntrinsics)) ||
      !isProperRotation(camera.rotation) || !isFiniteTriple(camera.translation) ||
      any(abs(camera.translation) > vec3f(MAXIMUM_DEPTH)) || !isFiniteValue(camera.threshold) ||
      camera.threshold < 0.0 || camera.threshold > MAXIMUM_DEPTH) { return 0u; }
  return select(1u, 2u, any(camera.translation != vec3f(0.0)));
}
`,
    body: /* wgsl */ `
nearestDepth[nearestDepthOffset + index] = NO_SOURCE;
owner[ownerOffset + index] = NO_SOURCE;
if (index == 0u) {
  cameraState[cameraStateOffset] = cameraMode();
  ${hasApproximation ? 'approximation[approximationOffset] = 1u;' : ''}
}
`
  };
}

export function getDepthReprojectionProjectWGSL(hasInputValidity: boolean) {
  return {
    declarations: /* wgsl */ `
${MISSING_DECLARATIONS}
${OUTPUT_GRID_DECLARATIONS}
${DEPTH_RANGE_WGSL}
${CAMERA_WGSL}
${FORWARD_WGSL}
${VOXEL_PLANE_ARITHMETIC_WGSL}
override WIDTH: u32;

// Sign of focal * (rayAxis * sourceDepth + translationAxis) minus
// (binBoundary - principal) * (rayZ * sourceDepth + translationZ).
// Keep all six binary32 products as integers to preserve the sign through cancellation.
fn projectedTieRoundsUp(focal: f32, ray: vec2f, translation: vec2f, sourceDepth: f32,
                       binBoundary: f32, principal: f32) -> bool {
  var boundaryResidual: VoxelSum;
  addVoxelProduct(&boundaryResidual, vec3f(focal, ray.x, sourceDepth), false);
  addVoxelProduct(&boundaryResidual, vec3f(focal, translation.x, 1.0), false);
  addVoxelProduct(&boundaryResidual, vec3f(binBoundary, ray.y, sourceDepth), true);
  addVoxelProduct(&boundaryResidual, vec3f(binBoundary, translation.y, 1.0), true);
  addVoxelProduct(&boundaryResidual, vec3f(principal, ray.y, sourceDepth), false);
  addVoxelProduct(&boundaryResidual, vec3f(principal, translation.y, 1.0), false);
  return voxelSumSign(&boundaryResidual) >= 0;
}
`,
    body: /* wgsl */ `
let record = projectedOffset + ${PROJECTED_WORDS}u * index;
projected[record] = NO_SOURCE;
projected[record + 1u] = NO_SOURCE;
if (cameraState[cameraStateOffset] == 0u) { return; }
${hasInputValidity ? 'if (sourceUsable[sourceUsableOffset + index] == 0u) { return; }' : ''}
let sourceDepth = previousDepth[previousDepthOffset + index];
if (!isUsableDepthKey(bitcast<u32>(sourceDepth))) { return; }

let camera = readCamera();
let pixel = vec2f(f32(index % WIDTH), f32(index / WIDTH));
let ray = transformedRay(camera, pixel);
let point = pointAlongRay(camera, ray, sourceDepth);
let key = bitcast<u32>(point.z);
if (!isUsableDepthKey(key)) { return; }
let extent = vec2f(f32(OUTPUT_WIDTH), f32(OUTPUT_HEIGHT));
let lower = floor(projectPinhole(point, camera.currentIntrinsics));
if (any(lower < vec2f(-1.0)) || any(lower >= extent)) { return; }
// Use the rounded projection only to choose the integer bin. Compare the half-pixel
// boundary before adding the principal point or dividing by depth can hide a small offset.
let binBoundary = lower + vec2f(0.5);
let principal = principalPointOf(camera.currentIntrinsics);
let halfBoundary = binBoundary - principal;
let focal = focalLengthOf(camera.currentIntrinsics);
let numerator = focal * point.xy;
let boundaryAtDepth = halfBoundary * point.z;
// Leave the original comparison in place on each axis with distinct products.
var roundUp = numerator >= halfBoundary * point.z;
if (numerator.x == boundaryAtDepth.x) {
  roundUp.x = projectedTieRoundsUp(focal.x, ray.xz, camera.translation.xz, sourceDepth,
                                   binBoundary.x, principal.x);
}
if (numerator.y == boundaryAtDepth.y) {
  roundUp.y = projectedTieRoundsUp(focal.y, ray.yz, camera.translation.yz, sourceDepth,
                                   binBoundary.y, principal.y);
}
let center = lower + select(vec2f(0.0), vec2f(1.0), roundUp);
if (any(center < vec2f(0.0)) || any(center >= extent)) {
  return;
}
let destination = u32(center.y) * OUTPUT_WIDTH + u32(center.x);
projected[record] = destination;
projected[record + 1u] = key;
atomicMin(&nearestDepth[nearestDepthOffset + destination], key);
`
  };
}

export const DEPTH_REPROJECTION_OWNERS_WGSL = {
  declarations: MISSING_DECLARATIONS,
  body: /* wgsl */ `
let record = projectedOffset + ${PROJECTED_WORDS}u * index;
let destination = projected[record];
if (destination == NO_SOURCE) { return; }
if (projected[record + 1u] == nearestDepth[nearestDepthOffset + destination]) {
  atomicMin(&owner[ownerOffset + destination], index);
}
`
};

export function getDepthReprojectionEdgesWGSL(hasInputValidity: boolean) {
  return {
    declarations: /* wgsl */ `
${MISSING_DECLARATIONS}
${OUTPUT_GRID_DECLARATIONS}
${DEPTH_RANGE_WGSL}
${CAMERA_WGSL}
${FORWARD_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
const EDGE_COORDINATE_LIMIT: f32 = ${MAXIMUM_PROJECTED_EDGE_COORDINATE};

fn projectPoint(camera: CameraMapping, ray: vec3f, depth: f32) -> vec3f {
  let point = pointAlongRay(camera, ray, depth);
  if (!isUsableDepthKey(bitcast<u32>(point.z))) { return vec3f(0.0); }
  return vec3f(projectPinhole(point, camera.currentIntrinsics), point.z);
}

fn makeEdge(
  camera: CameraMapping, pixel: vec2f, across: vec2f, firstDepth: f32, neighbor: u32
) -> vec3u {
  ${hasInputValidity ? 'if (sourceUsable[sourceUsableOffset + neighbor] == 0u) { return vec3u(NO_SOURCE); }' : ''}
  let secondDepth = previousDepth[previousDepthOffset + neighbor];
  if (!isUsableDepthKey(bitcast<u32>(secondDepth)) ||
      abs(firstDepth - secondDepth) <= camera.threshold) { return vec3u(NO_SOURCE); }

  // Evaluate two depths on the same boundary ray, so magnification alone never opens an edge.
  let midpoint = pixel + 0.5 * across;
  let ray = transformedRay(camera, midpoint);
  let first = projectPoint(camera, ray, firstDepth);
  let second = projectPoint(camera, ray, secondDepth);
  let farDepth = max(firstDepth, secondDepth);
  let tangentPixel = midpoint + 0.5 * across.yx;
  let tangentPoint = projectPoint(camera, transformedRay(camera, tangentPixel), farDepth);
  let firstIsFar = firstDepth > secondDepth;
  let farBoundary = select(second, first, firstIsFar);
  let farCenterPixel = pixel + select(across, vec2f(0.0), firstIsFar);
  let farCenter = projectPoint(camera, transformedRay(camera, farCenterPixel), farDepth);
  if (first.z == 0.0 || second.z == 0.0 || tangentPoint.z == 0.0 || farCenter.z == 0.0 ||
      any(abs(first.xy) > vec2f(EDGE_COORDINATE_LIMIT)) ||
      any(abs(second.xy) > vec2f(EDGE_COORDINATE_LIMIT)) ||
      any(abs(farCenter.xy) > vec2f(EDGE_COORDINATE_LIMIT)) ||
      any(abs(tangentPoint.xy) > vec2f(EDGE_COORDINATE_LIMIT))) { return vec3u(NO_SOURCE); }

  let tangent = tangentPoint.xy - farBoundary.xy;
  let normal = vec2f(tangent.y, -tangent.x);
  let acrossEdge = (farCenter.xy - farBoundary.xy) * select(1.0, -1.0, firstIsFar);
  let opening = dot(normal, second.xy - first.xy) * sign(dot(normal, acrossEdge));
  if (opening <= 0.00001 * max(abs(normal.x), abs(normal.y))) { return vec3u(NO_SOURCE); }

  // Clip the interval on its dominant axis; the rasterizer clips the other axis per sample.
  let displacement = second.xy - first.xy;
  let vertical = abs(displacement.y) > abs(displacement.x);
  let start = select(first.xy, first.yx, vertical);
  let end = select(second.xy, second.yx, vertical);
  let firstStep = ceil(max(0.0, min(start.x, end.x)));
  let lastStep = floor(min(f32(select(OUTPUT_WIDTH, OUTPUT_HEIGHT, vertical) - 1u),
                           max(start.x, end.x)));
  if (lastStep < firstStep) { return vec3u(NO_SOURCE); }

  let slope = (end.y - start.y) / (end.x - start.x);
  let minorAtFirstStep = fma(firstStep - start.x, slope, start.y);
  // Bits 0–15 hold the first step, bits 16–30 the last, and bit 31 the dominant axis.
  let extent = u32(firstStep) | (u32(lastStep) << 16u) | select(0u, 0x80000000u, vertical);
  return vec3u(extent, bitcast<u32>(minorAtFirstStep), bitcast<u32>(slope));
}
`,
    body: /* wgsl */ `
edgeAddresses[edgeAddressesOffset + index] = 0u;
if (cameraState[cameraStateOffset] != 2u) { return; }
${hasInputValidity ? 'if (sourceUsable[sourceUsableOffset + index] == 0u) { return; }' : ''}
let firstDepth = previousDepth[previousDepthOffset + index];
if (!isUsableDepthKey(bitcast<u32>(firstDepth))) { return; }

let camera = readCamera();
let column = index % WIDTH;
let row = index / WIDTH;
let pixel = vec2f(f32(column), f32(row));
var rightEdge = vec3u(NO_SOURCE);
var downEdge = vec3u(NO_SOURCE);
if (column + 1u < WIDTH) {
  rightEdge = makeEdge(camera, pixel, vec2f(1.0, 0.0), firstDepth, index + 1u);
}
if (row + 1u < HEIGHT) {
  downEdge = makeEdge(camera, pixel, vec2f(0.0, 1.0), firstDepth, index + WIDTH);
}
if (rightEdge.x == NO_SOURCE && downEdge.x == NO_SOURCE) { return; }
let rightRecord = rightEdgesOffset + ${EDGE_WORDS}u * index;
rightEdges[rightRecord] = rightEdge.x;
rightEdges[rightRecord + 1u] = rightEdge.y;
rightEdges[rightRecord + 2u] = rightEdge.z;
let downRecord = downEdgesOffset + ${EDGE_WORDS}u * index;
downEdges[downRecord] = downEdge.x;
downEdges[downRecord + 1u] = downEdge.y;
downEdges[downRecord + 2u] = downEdge.z;
edgeAddresses[edgeAddressesOffset + index] = index + 1u;
`
  };
}

export const DEPTH_REPROJECTION_STAMP_WGSL = {
  declarations: /* wgsl */ `
${MISSING_DECLARATIONS}
${OUTPUT_GRID_DECLARATIONS}
${ROUND_CENTER_WGSL}
const EDGE_WORKGROUP_SIZE = ${EDGE_WORKGROUP_SIZE}u;

fn stampEdge(extent: u32, minorStart: f32, slope: f32, lane: u32) {
  if (extent == NO_SOURCE) { return; }
  let firstStep = extent & 0xffffu;
  let lastStep = (extent >> 16u) & 0x7fffu;
  let vertical = (extent & 0x80000000u) != 0u;
  let minorExtent = f32(select(OUTPUT_HEIGHT, OUTPUT_WIDTH, vertical));
  // The grid cap gives at most 64 steps per lane for each of the two incident edges.
  for (var offset = lane; firstStep + offset <= lastStep; offset += EDGE_WORKGROUP_SIZE) {
    let minor = roundCenter(fma(f32(offset), slope, minorStart));
    if (minor >= 0.0 && minor < minorExtent) {
      let major = firstStep + offset;
      let destination = select(u32(minor) * OUTPUT_WIDTH + major,
                               major * OUTPUT_WIDTH + u32(minor), vertical);
      atomicMin(&owner[ownerOffset + destination], EDGE_GAP);
    }
  }
}
`,
  body: /* wgsl */ `
if (workgroupIndex >= edgeCount[edgeCountOffset]) { return; }
let source = compactedEdges[compactedEdgesOffset + workgroupIndex] - 1u;
let rightRecord = rightEdgesOffset + ${EDGE_WORDS}u * source;
let downRecord = downEdgesOffset + ${EDGE_WORDS}u * source;
stampEdge(rightEdges[rightRecord], bitcast<f32>(rightEdges[rightRecord + 1u]),
          bitcast<f32>(rightEdges[rightRecord + 2u]), localInvocationIndex);
stampEdge(downEdges[downRecord], bitcast<f32>(downEdges[downRecord + 1u]),
          bitcast<f32>(downEdges[downRecord + 2u]), localInvocationIndex);
`
};

const COVERAGE_WGSL = /* wgsl */ `
struct ProjectionSignificand {
  bits: u32,
  exponent: i32,
}

fn projectionSignificand(value: f32) -> ProjectionSignificand {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let fraction = magnitude & 0x7fffffu;
  if (exponent != 0u) {
    return ProjectionSignificand(0x800000u | fraction, i32(exponent));
  }
  let shift = countLeadingZeros(fraction) - 8u;
  return ProjectionSignificand(fraction << shift, 1 - i32(shift));
}

struct ProjectionProduct {
  words: vec2u,
  exponent: i32,
}

fn projectionProduct(first: vec2f) -> ProjectionProduct {
  let left = projectionSignificand(first.x);
  let right = projectionSignificand(first.y);
  let product = multiply24(left.bits, right.bits);
  let exponent = left.exponent + right.exponent;
  // The 48-bit product leads at bit 46 or 47. Align both at bit 47.
  if (product.y < 0x8000u) {
    return ProjectionProduct(vec2u(product.x << 1u, (product.y << 1u) | (product.x >> 31u)),
                             exponent - 1);
  }
  return ProjectionProduct(product, exponent);
}

fn compareProjectionProducts(first: vec2f, second: vec2f) -> i32 {
  let firstSign = i32(sign(first.x) * sign(first.y));
  let secondSign = i32(sign(second.x) * sign(second.y));
  if (firstSign != secondSign) { return select(-1, 1, firstSign > secondSign); }
  if (firstSign == 0) { return 0; }
  let left = projectionProduct(first);
  let right = projectionProduct(second);
  if (left.exponent != right.exponent) {
    return firstSign * select(-1, 1, left.exponent > right.exponent);
  }
  if (left.words.y != right.words.y) {
    return firstSign * select(-1, 1, left.words.y > right.words.y);
  }
  if (left.words.x != right.words.x) {
    return firstSign * select(-1, 1, left.words.x > right.words.x);
  }
  return 0;
}

// Bounds store (numerator, positive denominator, open flag). Keep the ratio
// itself so two crossings which round to the same metric depth remain distinct.
struct DepthInterval {
  lower: vec3f,
  upper: vec3f,
  valid: u32,
}

fn compareDepthBounds(first: vec3f, second: vec3f) -> i32 {
  let firstDepth = first.x / first.y;
  let secondDepth = second.x / second.y;
  // Two f32 divisions can each round by a few ulps. Compare the integer
  // cross-products when the rounded quotients are close.
  let uncertainty = 0.00000095367431640625 * max(abs(firstDepth), abs(secondDepth));
  if (abs(firstDepth - secondDepth) > uncertainty) {
    return select(-1, 1, firstDepth > secondDepth);
  }
  return compareProjectionProducts(vec2f(first.x, second.y), vec2f(second.x, first.y));
}

fn clipHalfSpace(interval: DepthInterval, offset: f32, slope: f32,
                 strictBoundary: bool) -> DepthInterval {
  if (interval.valid == 0u) { return interval; }
  if (slope == 0.0) {
    return DepthInterval(interval.lower, interval.upper,
      select(0u, 1u, offset > 0.0 || (offset == 0.0 && !strictBoundary)));
  }
  let bound = vec3f(select(offset, -offset, slope > 0.0), abs(slope),
                   select(0.0, 1.0, strictBoundary));
  var lower = interval.lower;
  var upper = interval.upper;
  if (slope > 0.0) {
    let order = compareDepthBounds(bound, lower);
    if (order < 0 || (order == 0 && (!strictBoundary || lower.z == 1.0))) { return interval; }
    lower = bound;
  } else {
    let order = compareDepthBounds(bound, upper);
    if (order > 0 || (order == 0 && (!strictBoundary || upper.z == 1.0))) { return interval; }
    upper = bound;
  }
  let order = compareDepthBounds(lower, upper);
  return DepthInterval(lower, upper, select(0u, 1u,
    order < 0 || (order == 0 && lower.z == 0.0 && upper.z == 0.0)));
}

fn sourcePlanes(point: vec3f, camera: CameraMapping) -> vec4f {
  let focalPoint = focalLengthOf(camera.previousIntrinsics) * point.xy;
  let principal = principalPointOf(camera.previousIntrinsics);
  let minimum = focalPoint + (principal + vec2f(0.5)) * point.z;
  let maximum = (vec2f(f32(WIDTH), f32(HEIGHT)) - vec2f(0.5) -
                 principal) * point.z - focalPoint;
  return vec4f(minimum, maximum);
}

// A plane with only one lateral term has a single focal denominator.
// Avoid multiplying it by the other focal length before evaluating its sign.
fn separablePlaneSign(horizontal: vec2f, vertical: vec2f, axial: f32,
                      focal: vec2f, fallback: f32) -> f32 {
  let hasHorizontal = horizontal.x != 0.0 && horizontal.y != 0.0;
  let hasVertical = vertical.x != 0.0 && vertical.y != 0.0;
  if (hasHorizontal && hasVertical) { return fallback; }
  if (!hasHorizontal && !hasVertical) { return axial; }
  let term = select(vertical, horizontal, hasHorizontal);
  let focus = select(focal.y, focal.x, hasHorizontal);
  return f32(compareProjectionProducts(term, vec2f(-axial, focus)));
}

fn isOutside(pixel: vec2f) -> bool {
  let mode = cameraState[cameraStateOffset];
  if (mode == 0u) { return false; }
  let camera = readCamera();
  // Accepted rotations can deviate from orthonormality. The cofactors invert the
  // actual forward map, and the validated determinant is positive.
  let rotation = camera.rotation;
  let cofactors = mat3x3f(cross(rotation[1], rotation[2]),
                        cross(rotation[2], rotation[0]),
                        cross(rotation[0], rotation[1]));
  let adjugate = transpose(cofactors);
  let focal = focalLengthOf(camera.currentIntrinsics);
  let centered = pixel - principalPointOf(camera.currentIntrinsics);
  let rayScale = focal.x * focal.y;
  // Keep the positive focal denominator out of the ray. Early division can turn
  // an exact open-edge tie (for example fx=82 against fx=41) into an interior point.
  let homogeneousTargetRay = vec3f(centered * focal.yx, rayScale);
  let direction = adjugate * homogeneousTargetRay;
  let slopes = sourcePlanes(direction, camera);
  if (mode == 1u) {
    if (direction.z <= 0.0) { return true; }
    let horizontal = sourcePlanes(adjugate[0], camera);
    let vertical = sourcePlanes(adjugate[1], camera);
    let axial = sourcePlanes(adjugate[2], camera);
    for (var plane = 0u; plane < 4u; plane++) {
      let side = separablePlaneSign(vec2f(horizontal[plane], centered.x),
                                   vec2f(vertical[plane], centered.y),
                                   axial[plane], focal, slopes[plane]);
      if (side < 0.0 || (side == 0.0 && plane >= 2u)) { return true; }
    }
    return false;
  }

  let origin = -(adjugate * camera.translation);
  let depthScale = dot(rotation[0], cofactors[0]) * rayScale;
  let offsets = sourcePlanes(origin, camera) * rayScale;
  let full = DepthInterval(vec3f(MINIMUM_DEPTH, 1.0, 0.0),
                           vec3f(MAXIMUM_DEPTH, 1.0, 0.0), 1u);
  var interval = clipHalfSpace(full,
    origin.z * rayScale - MINIMUM_DEPTH * depthScale, direction.z, false);
  interval = clipHalfSpace(interval, MAXIMUM_DEPTH * depthScale - origin.z * rayScale,
                           -direction.z, false);
  interval = clipHalfSpace(interval, offsets.x, slopes.x, false);
  interval = clipHalfSpace(interval, offsets.y, slopes.y, false);
  interval = clipHalfSpace(interval, offsets.z, slopes.z, true);
  interval = clipHalfSpace(interval, offsets.w, slopes.w, true);
  return interval.valid == 0u;
}
`;

export function getDepthReprojectionResolveWGSL(hasPreviousAge: boolean, hasFill: boolean) {
  return {
    declarations: /* wgsl */ `
${MISSING_DECLARATIONS}
${STATUS_DECLARATIONS}
${DEPTH_RANGE_WGSL}
${CAMERA_WGSL}
${EXACT_ORIENTATION_WGSL}
${COVERAGE_WGSL}
override OUTPUT_WIDTH: u32;
override WIDTH: u32;
override HEIGHT: u32;
${GET_NAN_WGSL}
const MAXIMUM_AGE = ${DEPTH_REPROJECTION_MAXIMUM_AGE}u;

${
  hasFill
    ? /* wgsl */ `
override OUTPUT_HEIGHT: u32;
override FILL_RADIUS: i32;

fn findDonor(column: u32, row: u32) -> u32 {
  var bestDistance = FILL_RADIUS * FILL_RADIUS + 1;
  var donor = NO_SOURCE;
  for (var rowDelta = -FILL_RADIUS; rowDelta <= FILL_RADIUS; rowDelta++) {
    let neighborRow = i32(row) + rowDelta;
    if (neighborRow < 0 || neighborRow >= i32(OUTPUT_HEIGHT)) { continue; }
    for (var columnDelta = -FILL_RADIUS; columnDelta <= FILL_RADIUS; columnDelta++) {
      let neighborColumn = i32(column) + columnDelta;
      if (neighborColumn < 0 || neighborColumn >= i32(OUTPUT_WIDTH)) { continue; }
      let distance = columnDelta * columnDelta + rowDelta * rowDelta;
      if (distance >= bestDistance) { continue; }
      let neighbor = u32(neighborRow) * OUTPUT_WIDTH + u32(neighborColumn);
      if (owner[ownerOffset + neighbor] < EDGE_GAP) {
        bestDistance = distance;
        donor = neighbor;
      }
    }
  }
  return donor;
}
`
    : ''
}
`,
    body: /* wgsl */ `
let column = index % OUTPUT_WIDTH;
let row = index / OUTPUT_WIDTH;
let source = owner[ownerOffset + index];
var pixelCode = STATUS_VALID;
var donor = index;
if (source >= EDGE_GAP) {
  donor = NO_SOURCE;
  if (source == EDGE_GAP) {
    pixelCode = STATUS_DISOCCLUSION;
  } else {
    let outside = isOutside(vec2f(f32(column), f32(row)));
    pixelCode = select(STATUS_HOLE, STATUS_OUTSIDE, outside);
    ${hasFill ? 'if (!outside) { donor = findDonor(column, row); }' : ''}
  }
}

var key = bitcast<u32>(getNaN());
var age = MISSING_AGE;
if (donor != NO_SOURCE) {
  key = nearestDepth[nearestDepthOffset + donor];
  let gap = min(frameGap[frameGapOffset], MAXIMUM_AGE);
  age = gap;
  ${
    hasPreviousAge
      ? /* wgsl */ `let donorSource = owner[ownerOffset + donor];
  age += min(previousAge[previousAgeOffset + donorSource], MAXIMUM_AGE - gap);`
      : ''
  }
}
let record = resolvedOffset + ${RESOLVED_WORDS}u * index;
resolved[record] = key;
resolved[record + 1u] = age;
resolved[record + 2u] = pixelCode;
`
  };
}

export function getDepthReprojectionPublishWGSL(hasFreshDepth: boolean, hasFreshValidity: boolean) {
  return {
    declarations: STATUS_DECLARATIONS + (hasFreshDepth ? DEPTH_RANGE_WGSL : ''),
    body: /* wgsl */ `
let record = resolvedOffset + ${RESOLVED_WORDS}u * index;
var depthKey = resolved[record];
var age = resolved[record + 1u];
var pixelCode = resolved[record + 2u];
${
  hasFreshDepth
    ? /* wgsl */ `
let freshKey = bitcast<u32>(freshDepth[freshDepthOffset + index]);
if (isUsableDepthKey(freshKey)${hasFreshValidity ? ' && freshUsable[freshUsableOffset + index] != 0u' : ''}) {
  depthKey = freshKey;
  age = 0u;
  pixelCode = STATUS_VALID;
}
`
    : ''
}
depthOut[depthOutOffset + index] = bitcast<f32>(depthKey);
validityOut[validityOutOffset + index] = select(0u, 1u, age != MISSING_AGE);
ageOut[ageOutOffset + index] = age;
pixelStatusOut[pixelStatusOutOffset + index] = pixelCode;
fractionOut[fractionOutOffset + index] = select(0.0, 1.0, age != MISSING_AGE && age != 0u);
`
  };
}
