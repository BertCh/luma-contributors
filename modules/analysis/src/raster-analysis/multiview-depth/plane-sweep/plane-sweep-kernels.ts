// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  PLANE_SWEEP_EXTRINSIC_WORDS,
  PLANE_SWEEP_INTRINSIC_WORDS,
  PLANE_SWEEP_MAXIMUM_POINT_MAGNITUDE,
  PLANE_SWEEP_MAXIMUM_VIEW_COUNT,
  PLANE_SWEEP_MINIMUM_DEPTH,
  PLANE_SWEEP_MINIMUM_POINT_FOCAL_LENGTH,
  PLANE_SWEEP_POSITION_WORDS,
  PLANE_SWEEP_RESULT_WORDS,
  PLANE_SWEEP_SCORE_WORDS,
  PLANE_SWEEP_WARP_WORDS
} from './plane-sweep-parameters';

const FINITE_VECTOR_WGSL = `${IS_FINITE_VALUE_WGSL}
fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}`;

const FLOAT32_EPSILON = 2 ** -23;
const PLANE_DEPTH_WGSL = `
override PLANE_COUNT: u32;`;

const PLANE_DEPTH_LOOKUP_WGSL = `${PLANE_DEPTH_WGSL}
fn getPlaneDepth(planeIndex: u32) -> f32 {
  return sweepGeometry[sweepGeometryOffset + planeIndex];
}`;

const READ_CAMERA_WGSL = `struct CameraPose {
  rotation: mat3x3f,
  translation: vec3f,
}

fn readPose(viewIndex: u32) -> CameraPose {
  let base = extrinsicsOffset + viewIndex * ${PLANE_SWEEP_EXTRINSIC_WORDS}u;
  // Buffers store rows. WGSL matrix constructors take columns.
  let rotation = mat3x3f(
    vec3f(extrinsics[base], extrinsics[base + 4u], extrinsics[base + 8u]),
    vec3f(extrinsics[base + 1u], extrinsics[base + 5u], extrinsics[base + 9u]),
    vec3f(extrinsics[base + 2u], extrinsics[base + 6u], extrinsics[base + 10u])
  );
  return CameraPose(rotation,
    vec3f(extrinsics[base + 3u], extrinsics[base + 7u], extrinsics[base + 11u]));
}

fn readCalibration(viewIndex: u32) -> mat3x3f {
  let base = intrinsicsOffset + viewIndex * ${PLANE_SWEEP_INTRINSIC_WORDS}u;
  return mat3x3f(
    vec3f(intrinsics[base], intrinsics[base + 3u], intrinsics[base + 6u]),
    vec3f(intrinsics[base + 1u], intrinsics[base + 4u], intrinsics[base + 7u]),
    vec3f(intrinsics[base + 2u], intrinsics[base + 5u], intrinsics[base + 8u])
  );
}`;

const INVERT_POSE_ROTATION_WGSL = `fn invertPoseRotation(rotation: mat3x3f) -> mat3x3f {
  // Calibration admits small departures from orthonormality. Construct the inverse
  // columns as the reciprocal basis of the rows of the supplied rotation.
  let rows = transpose(rotation);
  let firstColumn = cross(rows[1], rows[2]);
  let secondColumn = cross(rows[2], rows[0]);
  let thirdColumn = cross(rows[0], rows[1]);
  let determinant = dot(rows[0], firstColumn);
  return mat3x3f(firstColumn / determinant, secondColumn / determinant, thirdColumn / determinant);
}`;

export const PLANE_SWEEP_CAMERA_WGSL = `${FINITE_VECTOR_WGSL}
${PLANE_DEPTH_WGSL}
override VIEW_COUNT: u32;
override MINIMUM_SUPPORT: u32;

const IDENTITY_MATRIX = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));

${READ_CAMERA_WGSL}

fn isValidCamera(pose: CameraPose, calibration: mat3x3f) -> bool {
  let first = pose.rotation[0];
  let second = pose.rotation[1];
  let third = pose.rotation[2];
  let tolerance = 0.001;
  return isFiniteVector(first) && isFiniteVector(second) && isFiniteVector(third) &&
    isFiniteVector(pose.translation) &&
    abs(dot(first, first) - 1.0) <= tolerance && abs(dot(second, second) - 1.0) <= tolerance &&
    abs(dot(third, third) - 1.0) <= tolerance && abs(dot(first, second)) <= tolerance &&
    abs(dot(first, third)) <= tolerance && abs(dot(second, third)) <= tolerance &&
    dot(cross(first, second), third) > 0.0 &&
    isFiniteVector(calibration[0]) && isFiniteVector(calibration[1]) &&
    isFiniteVector(calibration[2]) && calibration[0].x > 0.0 && calibration[1].y > 0.0 &&
    calibration[0].y == 0.0 && calibration[0].z == 0.0 && calibration[1].z == 0.0 &&
    calibration[2].z == 1.0;
}

fn invertCalibration(calibration: mat3x3f) -> mat3x3f {
  let inverseFocalX = 1.0 / calibration[0].x;
  let inverseFocalY = 1.0 / calibration[1].y;
  let inverseSkew = -calibration[1].x * inverseFocalX * inverseFocalY;
  let center = calibration[2].xy;
  return mat3x3f(
    vec3f(inverseFocalX, 0.0, 0.0),
    vec3f(inverseSkew, inverseFocalY, 0.0),
    vec3f(-center.x * inverseFocalX - center.y * inverseSkew, -center.y * inverseFocalY, 1.0)
  );
}

${INVERT_POSE_ROTATION_WGSL}

fn maximumMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(max(magnitude.x, magnitude.y), magnitude.z);
}

fn sameMatrix(first: mat3x3f, second: mat3x3f) -> bool {
  return all(first[0] == second[0]) && all(first[1] == second[1]) && all(first[2] == second[2]);
}

fn writeWarpRow(base: u32, row: vec3f, translation: f32) {
  sweepGeometry[base] = row.x;
  sweepGeometry[base + 1u] = row.y;
  sweepGeometry[base + 2u] = row.z;
  sweepGeometry[base + 3u] = translation;
}`;

export function getPlaneSweepCameraBody(hasInputComplete: boolean): string {
  return `
complete[completeOffset] = 0u;
approximation[approximationOffset] = 0u;
${hasInputComplete ? 'if (inputComplete[inputCompleteOffset] != 1u) { return; }' : ''}
let minimumDepth = parameters[parametersOffset];
let maximumDepth = parameters[parametersOffset + 1u];
let maximumError = parameters[parametersOffset + 2u];
if (!isFiniteValue(minimumDepth) || minimumDepth < ${PLANE_SWEEP_MINIMUM_DEPTH} ||
    !isFiniteValue(maximumDepth) || maximumDepth <= minimumDepth ||
    !isFiniteValue(maximumError) || maximumError < 0.0 || maximumError > 1.0) {
  return;
}
// Generate and certify the actual float32 hypotheses once. Scoring and publication use these
// same words, including when the requested range spans only a few representable depths.
sweepGeometry[sweepGeometryOffset] = minimumDepth;
var previousDepth = minimumDepth;
for (var planeIndex = 1u; planeIndex < PLANE_COUNT; planeIndex++) {
  let fraction = f32(planeIndex) / f32(PLANE_COUNT - 1u);
  let depth = select(min(maximumDepth, minimumDepth + (maximumDepth - minimumDepth) * fraction),
    maximumDepth, planeIndex == PLANE_COUNT - 1u);
  if (!(depth > previousDepth)) { return; }
  sweepGeometry[sweepGeometryOffset + planeIndex] = depth;
  previousDepth = depth;
}
let referencePose = readPose(0u);
let referenceCalibration = readCalibration(0u);
if (!isValidCamera(referencePose, referenceCalibration)) { return; }
let inverseReferenceRotation = invertPoseRotation(referencePose.rotation);
let referenceCenter = inverseReferenceRotation * -referencePose.translation;
if (!isFiniteVector(referenceCenter)) { return; }
let inverseCalibration = invertCalibration(referenceCalibration);
var baselineCount = 0u;
for (var viewIndex = 1u; viewIndex < VIEW_COUNT; viewIndex++) {
  let sourcePose = readPose(viewIndex);
  let sourceCalibration = readCalibration(viewIndex);
  if (!isValidCamera(sourcePose, sourceCalibration)) { return; }
  let sameRotation = sameMatrix(sourcePose.rotation, referencePose.rotation);
  var inverseSourceRotation = inverseReferenceRotation;
  if (!sameRotation) { inverseSourceRotation = invertPoseRotation(sourcePose.rotation); }
  let sourceCenter = inverseSourceRotation * -sourcePose.translation;
  let centerDifference = referenceCenter - sourceCenter;
  if (!isFiniteVector(centerDifference)) { return; }
  // The translation magnitude sets the scale of both three-term center dot products.
  // Allow 16 float32 epsilons at that scale for the two dot products and their difference.
  let translationScale = max(maximumMagnitude(referencePose.translation), maximumMagnitude(sourcePose.translation));
  let coincidenceBound = ${16 * FLOAT32_EPSILON} * translationScale;
  var projectedTranslation = vec3f(0.0);
  if (maximumMagnitude(centerDifference) > coincidenceBound) {
    projectedTranslation = sourceCalibration * (sourcePose.rotation * centerDifference);
  }

  // Identical orientation and calibration produce an exact identity ray map.
  var warpRows = IDENTITY_MATRIX;
  if (!sameRotation || !sameMatrix(sourceCalibration, referenceCalibration)) {
    var relativeRotation = IDENTITY_MATRIX;
    if (!sameRotation) { relativeRotation = sourcePose.rotation * inverseReferenceRotation; }
    warpRows = transpose(sourceCalibration * relativeRotation * inverseCalibration);
  }
  if (!isFiniteVector(projectedTranslation) || !isFiniteVector(warpRows[0]) ||
      !isFiniteVector(warpRows[1]) || !isFiniteVector(warpRows[2])) { return; }
  // The smallest depth bounds the translation division for every swept plane.
  if (!isFiniteVector(projectedTranslation / minimumDepth)) { return; }
  let base = sweepGeometryOffset + PLANE_COUNT + viewIndex * ${PLANE_SWEEP_WARP_WORDS}u;
  writeWarpRow(base, warpRows[0], projectedTranslation.x);
  writeWarpRow(base + 4u, warpRows[1], projectedTranslation.y);
  writeWarpRow(base + 8u, warpRows[2], projectedTranslation.z);
  if (any(projectedTranslation != vec3f(0.0))) { baselineCount++; }
}
if (baselineCount < MINIMUM_SUPPORT) { return; }
complete[completeOffset] = 1u;
approximation[approximationOffset] = 1u;`;
}

export function getPlaneSweepScoreWGSL(hasImageMask: boolean): string {
  return `${FINITE_VECTOR_WGSL}${PLANE_DEPTH_LOOKUP_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
override VIEW_COUNT: u32;
override MINIMUM_SUPPORT: u32;

struct PlaneWarp {
  horizontal: vec4f,
  vertical: vec4f,
  forward: vec4f,
}

fn readWarpRow(base: u32) -> vec4f {
  return vec4f(sweepGeometry[base], sweepGeometry[base + 1u], sweepGeometry[base + 2u], sweepGeometry[base + 3u]);
}

fn snapPixelCenter(coordinate: f32) -> f32 {
  // Snap before bounds and mask checks, including just outside the outermost pixel centers.
  let nearest = round(coordinate);
  let tolerance = ${4 * FLOAT32_EPSILON} * max(1.0, abs(nearest));
  return select(coordinate, nearest, abs(coordinate - nearest) <= tolerance);
}

fn readImageValue(viewIndex: u32, pixel: vec2u) -> f32 {
  let word = (viewIndex * HEIGHT + pixel.y) * WIDTH + pixel.x;
  ${hasImageMask ? 'if (imageMask[imageMaskOffset + word] == 0u) { return -1.0; }' : ''}
  let value = imageValues[imageValuesOffset + word];
  if (!isFiniteValue(value) || value < 0.0 || value > 1.0) { return -1.0; }
  return value;
}

fn readImageLine(viewIndex: u32, pixel: vec2u, fraction: f32) -> f32 {
  let left = readImageValue(viewIndex, pixel);
  if (left < 0.0 || fraction == 0.0) { return left; }
  let right = readImageValue(viewIndex, pixel + vec2u(1u, 0u));
  if (right < 0.0) { return -1.0; }
  return left + (right - left) * fraction;
}

fn readWarpedImage(viewIndex: u32, warp: PlaneWarp, pixel: vec2i, depth: f32) -> f32 {
  // Divide by reference depth before projection: h = (K_s R K_r^-1)p + (K_s t)/z.
  let ray = vec3f(vec2f(pixel), 1.0);
  let projected = vec3f(dot(warp.horizontal.xyz, ray), dot(warp.vertical.xyz, ray),
    dot(warp.forward.xyz, ray)) + vec3f(warp.horizontal.w, warp.vertical.w, warp.forward.w) / depth;
  if (!isFiniteVector(projected) || projected.z <= 0.0) { return -1.0; }
  let dividedPoint = projected.xy / projected.z;
  if (!isFiniteValue(dividedPoint.x) || !isFiniteValue(dividedPoint.y)) { return -1.0; }
  let point = vec2f(snapPixelCenter(dividedPoint.x), snapPixelCenter(dividedPoint.y));
  if (any(point < vec2f(0.0)) ||
      any(point > vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)))) { return -1.0; }
  let lower = floor(point);
  let fraction = point - lower;
  let corner = vec2u(lower);
  let top = readImageLine(viewIndex, corner, fraction.x);
  if (top < 0.0 || fraction.y == 0.0) { return top; }
  let bottom = readImageLine(viewIndex, corner + vec2u(0u, 1u), fraction.x);
  if (bottom < 0.0) { return -1.0; }
  return top + (bottom - top) * fraction.y;
}

fn getViewCost(viewIndex: u32, warp: PlaneWarp, center: vec2i, depth: f32) -> f32 {
  var difference = 0.0;
  var tapCount = 0u;
  for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
      let pixel = center + vec2i(columnDelta, rowDelta);
      if (any(pixel < vec2i(0)) || any(pixel >= vec2i(i32(WIDTH), i32(HEIGHT)))) { continue; }
      let referenceValue = readImageValue(0u, vec2u(pixel));
      if (referenceValue < 0.0) { continue; }
      let sourceValue = readWarpedImage(viewIndex, warp, pixel, depth);
      if (sourceValue < 0.0) { return -1.0; }
      difference += abs(referenceValue - sourceValue);
      tapCount++;
    }
  }
  // The caller has already checked the reference center, so at least one tap is usable.
  return difference / f32(tapCount);
}`;
}

export const PLANE_SWEEP_SCORE_BODY = `
let destination = scoresOffset + index * ${PLANE_SWEEP_SCORE_WORDS}u;
scores[destination] = 0.0;
scores[destination + 1u] = 0.0;
if (complete[completeOffset] != 1u) { return; }
let pixelIndex = index / PLANE_COUNT;
let center = vec2u(pixelIndex % WIDTH, pixelIndex / WIDTH);
if (readImageValue(0u, center) < 0.0) { return; }
let depth = getPlaneDepth(index % PLANE_COUNT);
let maximumError = parameters[parametersOffset + 2u];
var bestCosts: array<f32, ${PLANE_SWEEP_MAXIMUM_VIEW_COUNT - 1}>;
var supportCount = 0u;
for (var viewIndex = 1u; viewIndex < VIEW_COUNT; viewIndex++) {
  let base = sweepGeometryOffset + PLANE_COUNT + viewIndex * ${PLANE_SWEEP_WARP_WORDS}u;
  let warp = PlaneWarp(readWarpRow(base), readWarpRow(base + 4u), readWarpRow(base + 8u));
  if (all(vec3f(warp.horizontal.w, warp.vertical.w, warp.forward.w) == vec3f(0.0))) { continue; }
  let cost = getViewCost(viewIndex, warp, vec2i(center), depth);
  if (cost < 0.0 || cost > maximumError) { continue; }
  // Insert into the sorted prefix containing only the lowest MINIMUM_SUPPORT costs.
  var position = min(supportCount, MINIMUM_SUPPORT);
  while (position > 0u) {
    let previous = bestCosts[position - 1u];
    if (cost >= previous) { break; }
    if (position < MINIMUM_SUPPORT) { bestCosts[position] = previous; }
    position--;
  }
  if (position < MINIMUM_SUPPORT) { bestCosts[position] = cost; }
  supportCount++;
}
if (supportCount < MINIMUM_SUPPORT) { return; }
var total = 0.0;
for (var rank = 0u; rank < MINIMUM_SUPPORT; rank++) { total += bestCosts[rank]; }
scores[destination] = total / f32(MINIMUM_SUPPORT);
scores[destination + 1u] = f32(supportCount);`;

export const PLANE_SWEEP_SELECT_WGSL = `${IS_FINITE_VALUE_WGSL}${PLANE_DEPTH_LOOKUP_WGSL}`;

export function getPlaneSweepSelectBody(hasPrior: boolean, hasPriorMask: boolean): string {
  return `
${
  hasPrior
    ? `
let priorDepth = priorValues[priorValuesOffset + index];
let hasPriorValue = isFiniteValue(priorDepth)${hasPriorMask ? ' && priorMask[priorMaskOffset + index] != 0u' : ''};
var hasUsablePrior = false;`
    : ''
}
var selected = 0xffffffffu;
var bestCost = 2.0;
var bestSupport = 0u;
${hasPrior ? 'var bestPriorDistance = 0.0;' : ''}
for (var planeIndex = 0u; planeIndex < PLANE_COUNT; planeIndex++) {
  let word = scoresOffset + (index * PLANE_COUNT + planeIndex) * ${PLANE_SWEEP_SCORE_WORDS}u;
  let supportCount = u32(scores[word + 1u]);
  if (supportCount == 0u) { continue; }
  let cost = scores[word];
  ${
    hasPrior
      ? `if (bestSupport == 0u && hasPriorValue) {
    hasUsablePrior = priorDepth >= getPlaneDepth(0u) && priorDepth <= getPlaneDepth(PLANE_COUNT - 1u);
  }
  var priorDistance = 0.0;
  if (hasUsablePrior) { priorDistance = abs(getPlaneDepth(planeIndex) - priorDepth); }`
      : ''
  }
  if (cost < bestCost || (cost == bestCost && (supportCount > bestSupport
      ${hasPrior ? '|| (supportCount == bestSupport && priorDistance < bestPriorDistance)' : ''}
    ))) {
    bestCost = cost;
    bestSupport = supportCount;
    ${hasPrior ? 'bestPriorDistance = priorDistance;' : ''}
    selected = planeIndex;
  }
}
let destination = resultsOffset + index * ${PLANE_SWEEP_RESULT_WORDS}u;
results[destination] = selected;
results[destination + 1u] = bestSupport;
results[destination + 2u] = 0x7fc00000u;
results[destination + 3u] = 0x7fc00000u;
if (bestSupport > 0u) {
  // Compare separate hypotheses rather than neighbouring samples of the same minimum.
  var secondCost = 2.0;
  for (var planeIndex = 0u; planeIndex < PLANE_COUNT; planeIndex++) {
    if (planeIndex + 1u >= selected && planeIndex <= selected + 1u) { continue; }
    let word = scoresOffset + (index * PLANE_COUNT + planeIndex) * ${PLANE_SWEEP_SCORE_WORDS}u;
    if (scores[word + 1u] > 0.0) { secondCost = min(secondCost, scores[word]); }
  }
  results[destination + 2u] = bitcast<u32>(getPlaneDepth(selected));
  let ambiguityValue = select(0.0, 1.0 - clamp(secondCost - bestCost, 0.0, 1.0), secondCost <= 1.0);
  results[destination + 3u] = bitcast<u32>(ambiguityValue);
}`;
}

export const PLANE_SWEEP_PUBLISH_BODY = `
let source = resultsOffset + index * ${PLANE_SWEEP_RESULT_WORDS}u;
let selected = results[source];
selectedPlane[selectedPlaneOffset + index] = selected;
support[supportOffset + index] = results[source + 1u];
validity[validityOffset + index] = select(0u, 1u, selected != 0xffffffffu);
depth[depthOffset + index] = bitcast<f32>(results[source + 2u]);
ambiguity[ambiguityOffset + index] = bitcast<f32>(results[source + 3u]);`;

export function getPlaneSweepPointsWGSL(hasReferenceImageWindow: boolean): string {
  return `${GET_NAN_WGSL}
${READ_CAMERA_WGSL}
${INVERT_POSE_ROTATION_WGSL}
override WIDTH: u32;
${
  hasReferenceImageWindow
    ? `override HEIGHT: u32;
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;`
    : ''
}

fn canUnproject(depth: f32, calibration: mat3x3f, pose: CameraPose) -> bool {
  let limit = ${PLANE_SWEEP_MAXIMUM_POINT_MAGNITUDE}.0;
  let focals = vec2f(calibration[0].x, calibration[1].y);
  let skewAndCenter = vec3f(calibration[1].x, calibration[2].xy);
  // With the largest local pixel below 2^11, the bounded focal, skew and center keep
  // the ray below 2^93 and the centered point below 2^119. Calibration certifies the
  // near-rigid inverse. The rotation bound keeps the inverse's inputs in range too.
  return depth <= limit && all(focals >= vec2f(${PLANE_SWEEP_MINIMUM_POINT_FOCAL_LENGTH})) &&
    all(focals <= vec2f(limit)) && all(abs(skewAndCenter) <= vec3f(limit)) &&
    all(abs(pose.translation) <= vec3f(limit)) && all(abs(pose.rotation[0]) <= vec3f(2.0)) &&
    all(abs(pose.rotation[1]) <= vec3f(2.0)) && all(abs(pose.rotation[2]) <= vec3f(2.0));
}`;
}

export function getPlaneSweepPointsBody(hasReferenceImageWindow: boolean): string {
  return `
let column = index % WIDTH;
let row = index / WIDTH;
${
  hasReferenceImageWindow
    ? `let sourceColumn = sourcePixelOrigin[sourcePixelOriginOffset];
let sourceRow = sourcePixelOrigin[sourcePixelOriginOffset + 1u];
var sourcePixel = 0xffffffffu;
// Validate the whole crop before any additions or products in the original image.
if (sourceColumn <= SOURCE_WIDTH - WIDTH && sourceRow <= SOURCE_HEIGHT - HEIGHT) {
  sourcePixel = (row + sourceRow) * SOURCE_WIDTH + column + sourceColumn;
}`
    : 'let sourcePixel = index;'
}
pixelRows[pixelRowsOffset + index] = sourcePixel;
var scenePoint = vec3f(getNaN());
var pointIsValid = 0u;
let resultWord = resultsOffset + index * ${PLANE_SWEEP_RESULT_WORDS}u;
if (sourcePixel != 0xffffffffu && results[resultWord] != 0xffffffffu) {
  let depth = bitcast<f32>(results[resultWord + 2u]);
  let calibration = readCalibration(0u);
  let pose = readPose(0u);
  if (canUnproject(depth, calibration, pose)) {
    // Grid-local centers and crop-adjusted principal points give the original ray with Z = 1.
    let rayY = (f32(row) - calibration[2].y) / calibration[1].y;
    let rayX = ((f32(column) - calibration[2].x) - calibration[1].x * rayY) / calibration[0].x;
    let centeredPoint = vec3f(rayX, rayY, 1.0) * depth - pose.translation;
    scenePoint = invertPoseRotation(pose.rotation) * centeredPoint;
    pointIsValid = 1u;
  }
}
// The binding is an array of words. A packed float32x3 row takes 12 bytes.
let positionWord = positionsOffset + index * ${PLANE_SWEEP_POSITION_WORDS}u;
positions[positionWord] = scenePoint.x;
positions[positionWord + 1u] = scenePoint.y;
positions[positionWord + 2u] = scenePoint.z;
pointValidity[pointValidityOffset + index] = pointIsValid;`;
}
