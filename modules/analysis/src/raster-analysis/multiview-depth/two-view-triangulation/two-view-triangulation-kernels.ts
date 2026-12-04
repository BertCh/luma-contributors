// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DIAGNOSTIC_WORDS,
  EXTRINSIC_WORDS,
  INTRINSIC_WORDS,
  MAXIMUM_PARALLAX,
  MAXIMUM_PIXEL_MAGNITUDE,
  MAXIMUM_TRANSLATION_MAGNITUDE,
  MINIMUM_FOCAL_LENGTH,
  MINIMUM_SOLVABLE_SINE,
  ROTATION_TOLERANCE
} from './two-view-triangulation-parameters';

export const PAIR_STATE_WGSL = /* wgsl */ `
const MISSING_ROW = 0xffffffffu;
const MISSING_FLOAT_WORD = 0x7fc00000u;
const LEFT_CAMERA = 0u;
const RIGHT_CAMERA = 1u;
const FIRST_MATCH = 2u;
const MATCH_COUNT_IN_PAIR = 3u;
const PAIR_READY = 4u;
const BASELINE_X = 5u;
const BASELINE_Y = 6u;
const BASELINE_Z = 7u;
const INTRINSIC_WORDS = ${INTRINSIC_WORDS}u;
const EXTRINSIC_WORDS = ${EXTRINSIC_WORDS}u;
`;

const PINHOLE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_PIXEL_MAGNITUDE = ${getWGSLFloatLiteral(MAXIMUM_PIXEL_MAGNITUDE)};
const MINIMUM_FOCAL_LENGTH = ${getWGSLFloatLiteral(MINIMUM_FOCAL_LENGTH)};
struct TriangulationCamera {
  focalLength: vec2<f32>,
  opticalCenter: vec2<f32>,
  skew: f32,
  canonical: bool,
  rotation: mat3x3<f32>,
  translation: vec3<f32>,
}

fn loadTriangulationCamera(row: u32) -> TriangulationCamera {
  let intrinsicBase = intrinsicsOffset + row * INTRINSIC_WORDS;
  let extrinsicBase = extrinsicsOffset + row * EXTRINSIC_WORDS;
  // The constructor takes columns. Transpose the three supplied W2C rows.
  let rotation = transpose(mat3x3<f32>(
    vec3<f32>(extrinsics[extrinsicBase], extrinsics[extrinsicBase + 1u], extrinsics[extrinsicBase + 2u]),
    vec3<f32>(extrinsics[extrinsicBase + 4u], extrinsics[extrinsicBase + 5u], extrinsics[extrinsicBase + 6u]),
    vec3<f32>(extrinsics[extrinsicBase + 8u], extrinsics[extrinsicBase + 9u], extrinsics[extrinsicBase + 10u])
  ));
  let translation = vec3<f32>(
    extrinsics[extrinsicBase + 3u], extrinsics[extrinsicBase + 7u], extrinsics[extrinsicBase + 11u]
  );
  return TriangulationCamera(
    vec2<f32>(intrinsics[intrinsicBase], intrinsics[intrinsicBase + 4u]),
    vec2<f32>(intrinsics[intrinsicBase + 2u], intrinsics[intrinsicBase + 5u]),
    intrinsics[intrinsicBase + 1u],
    intrinsics[intrinsicBase + 3u] == 0.0 && intrinsics[intrinsicBase + 6u] == 0.0 &&
      intrinsics[intrinsicBase + 7u] == 0.0 && intrinsics[intrinsicBase + 8u] == 1.0,
    rotation,
    translation
  );
}

fn finiteTriangulationVector(vector: vec3<f32>) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z);
}

fn maximumComponentMagnitude(vector: vec3<f32>) -> f32 {
  return max(abs(vector.x), max(abs(vector.y), abs(vector.z)));
}

fn supportedPixel(pixel: vec2<f32>) -> bool {
  return isFiniteValue(pixel.x) && isFiniteValue(pixel.y) &&
    all(abs(pixel) <= vec2<f32>(MAXIMUM_PIXEL_MAGNITUDE));
}
`;

const INVERSE_ROTATION_WGSL = /* wgsl */ `
// The accepted calibration tolerance permits a small departure from orthonormality.
// Use the inverse of the supplied matrix: the transpose alone can shift the ray origin.
fn inverseRotation(rotation: mat3x3<f32>) -> mat3x3<f32> {
  let firstCofactor = cross(rotation[1], rotation[2]);
  let secondCofactor = cross(rotation[2], rotation[0]);
  let thirdCofactor = cross(rotation[0], rotation[1]);
  let inverseDeterminant = 1.0 / dot(rotation[0], firstCofactor);
  return transpose(mat3x3<f32>(
    firstCofactor * inverseDeterminant,
    secondCofactor * inverseDeterminant,
    thirdCofactor * inverseDeterminant
  ));
}
`;

export const PREPARE_TRIANGULATION_WGSL = /* wgsl */ `
${PAIR_STATE_WGSL}
${PINHOLE_WGSL}
${INVERSE_ROTATION_WGSL}
override CAMERA_COUNT: u32;
override MATCH_COUNT: u32;
override USE_DLT: u32;

fn getCenterWords(center: vec3f) -> vec3u {
  let words = bitcast<vec3u>(center);
  // Either sign of zero encodes the same coordinate.
  return select(words, vec3u(0u), (words & vec3u(0x7fffffffu)) == vec3u(0u));
}

fn usableCamera(camera: TriangulationCamera) -> bool {
  let rows = transpose(camera.rotation);
  let first = rows[0];
  let second = rows[1];
  let third = rows[2];
  let tolerance = ${getWGSLFloatLiteral(ROTATION_TOLERANCE)};
  return camera.canonical &&
    finiteTriangulationVector(vec3<f32>(camera.focalLength, camera.skew)) &&
    supportedPixel(camera.opticalCenter) &&
    all(camera.focalLength >= vec2<f32>(MINIMUM_FOCAL_LENGTH)) &&
    all(camera.focalLength <= vec2<f32>(MAXIMUM_PIXEL_MAGNITUDE)) &&
    abs(camera.skew) <= MAXIMUM_PIXEL_MAGNITUDE &&
    finiteTriangulationVector(camera.translation) &&
    (USE_DLT == 0u ||
      maximumComponentMagnitude(camera.translation) <= ${getWGSLFloatLiteral(MAXIMUM_TRANSLATION_MAGNITUDE)}) &&
    finiteTriangulationVector(first) && finiteTriangulationVector(second) &&
    finiteTriangulationVector(third) &&
    abs(dot(first, first) - 1.0) <= tolerance &&
    abs(dot(second, second) - 1.0) <= tolerance &&
    abs(dot(third, third) - 1.0) <= tolerance &&
    abs(dot(first, second)) <= tolerance &&
    abs(dot(first, third)) <= tolerance &&
    abs(dot(second, third)) <= tolerance &&
    dot(cross(first, second), third) > 0.0;
}
`;

export const PREPARE_TRIANGULATION_BODY = /* wgsl */ `
let selected = winner[winnerOffset];
pairRow[pairRowOffset] = selected;
cameraRows[cameraRowsOffset] = MISSING_ROW;
cameraRows[cameraRowsOffset + 1u] = MISSING_ROW;
pairState[pairStateOffset + LEFT_CAMERA] = MISSING_ROW;
pairState[pairStateOffset + RIGHT_CAMERA] = MISSING_ROW;
pairState[pairStateOffset + FIRST_MATCH] = 0u;
pairState[pairStateOffset + MATCH_COUNT_IN_PAIR] = 0u;
pairState[pairStateOffset + PAIR_READY] = 0u;
if (selected == MISSING_ROW) { return; }

let descriptor = pairsOffset + 4u * selected;
let leftRow = pairs[descriptor];
let rightRow = pairs[descriptor + 1u];
let firstMatch = pairs[descriptor + 2u];
let matchCount = pairs[descriptor + 3u];
if (leftRow >= CAMERA_COUNT || rightRow >= CAMERA_COUNT || leftRow == rightRow ||
    firstMatch > MATCH_COUNT) {
  return;
}
if (matchCount > MATCH_COUNT - firstMatch) { return; }

cameraRows[cameraRowsOffset] = leftRow;
cameraRows[cameraRowsOffset + 1u] = rightRow;
pairState[pairStateOffset + LEFT_CAMERA] = leftRow;
pairState[pairStateOffset + RIGHT_CAMERA] = rightRow;
pairState[pairStateOffset + FIRST_MATCH] = firstMatch;
pairState[pairStateOffset + MATCH_COUNT_IN_PAIR] = matchCount;

let left = loadTriangulationCamera(leftRow);
let right = loadTriangulationCamera(rightRow);
let minimumParallax = parameters[parametersOffset];
let maximumResidual = parameters[parametersOffset + 1u];
if (!usableCamera(left) || !usableCamera(right) ||
    !isFiniteValue(minimumParallax) || minimumParallax < 0.0 ||
    minimumParallax > ${getWGSLFloatLiteral(MAXIMUM_PARALLAX)} ||
    !isFiniteValue(maximumResidual) || maximumResidual < 0.0) {
  return;
}
let leftInverse = inverseRotation(left.rotation);
let rightInverse = inverseRotation(right.rotation);
var baseline: vec3<f32>;
if (USE_DLT != 0u && all(left.rotation[0] == right.rotation[0]) &&
    all(left.rotation[1] == right.rotation[1]) && all(left.rotation[2] == right.rotation[2])) {
  // Equal rotations let DLT subtract the packed translations before absolute centers round.
  baseline = leftInverse * (left.translation - right.translation);
} else {
  // Compute the centers first when rotations differ. Subtracting translations in different
  // camera frames can round away a representable world-space displacement.
  let leftCenter = leftInverse * -left.translation;
  let rightCenter = rightInverse * -right.translation;
  // Midpoint eligibility depends on the rounded world centers. A floating-point
  // subtraction alone can be reassociated with the matrix products by the shader compiler.
  if (USE_DLT == 0u && all(getCenterWords(leftCenter) == getCenterWords(rightCenter))) { return; }
  baseline = rightCenter - leftCenter;
}
if (finiteTriangulationVector(baseline) && maximumComponentMagnitude(baseline) > 0.0) {
  if (USE_DLT != 0u) {
    pairState[pairStateOffset + BASELINE_X] = bitcast<u32>(baseline.x);
    pairState[pairStateOffset + BASELINE_Y] = bitcast<u32>(baseline.y);
    pairState[pairStateOffset + BASELINE_Z] = bitcast<u32>(baseline.z);
  }
  pairState[pairStateOffset + PAIR_READY] = 1u;
}
`;

const NORMALIZE_PIXEL_BODY = /* wgsl */ `
  let normalizedRow = (pixel.y - camera.opticalCenter.y) / camera.focalLength.y;
  let normalizedColumn =
    (pixel.x - camera.opticalCenter.x - camera.skew * normalizedRow) / camera.focalLength.x;`;

export const TRIANGULATE_WGSL = /* wgsl */ `
${PAIR_STATE_WGSL}
${PINHOLE_WGSL}
${INVERSE_ROTATION_WGSL}
${GET_NAN_WGSL}
${GUARDED_ATAN2_WGSL}
const DIAGNOSTIC_WORDS = ${DIAGNOSTIC_WORDS}u;

fn worldBearing(
  camera: TriangulationCamera, cameraToWorld: mat3x3<f32>, pixel: vec2<f32>
) -> vec3<f32> {${NORMALIZE_PIXEL_BODY}
  let bearing = vec3<f32>(normalizedColumn, normalizedRow, 1.0);
  if (!finiteTriangulationVector(bearing)) { return vec3<f32>(0.0); }
  let direction = cameraToWorld * (bearing / maximumComponentMagnitude(bearing));
  return normalize(direction);
}
`;

export const TRIANGULATE_DLT_WGSL = /* wgsl */ `${TRIANGULATE_WGSL}
fn normalizedTriangulationPixel(camera: TriangulationCamera, pixel: vec2<f32>) -> vec2<f32> {${NORMALIZE_PIXEL_BODY}
  return vec2<f32>(normalizedColumn, normalizedRow);
}
`;

const TRIANGULATION_INPUT_BODY = /* wgsl */ `
let destination = diagnosticsOffset + DIAGNOSTIC_WORDS * index;
let missing = getNaN();
diagnostics[destination] = missing;
diagnostics[destination + 1u] = missing;
diagnostics[destination + 2u] = missing;
// The scratch word for the iteration flag maps to zero padding in the public XYZ output.
diagnostics[destination + 3u] = 0.0;
diagnostics[destination + 4u] = missing;
diagnostics[destination + 5u] = missing;
diagnostics[destination + 6u] = missing;
diagnostics[destination + 7u] = missing;
diagnostics[destination + 8u] = missing;

let firstMatch = pairState[pairStateOffset + FIRST_MATCH];
if (pairState[pairStateOffset + PAIR_READY] == 0u || index < firstMatch) { return; }
if (index - firstMatch >= pairState[pairStateOffset + MATCH_COUNT_IN_PAIR]) { return; }

let observation = observationsOffset + index * 4u;
let leftPixel = vec2<f32>(observations[observation], observations[observation + 1u]);
let rightPixel = vec2<f32>(observations[observation + 2u], observations[observation + 3u]);
if (!supportedPixel(leftPixel) || !supportedPixel(rightPixel)) { return; }

let left = loadTriangulationCamera(pairState[pairStateOffset + LEFT_CAMERA]);
let right = loadTriangulationCamera(pairState[pairStateOffset + RIGHT_CAMERA]);
let leftInverse = inverseRotation(left.rotation);
let rightInverse = inverseRotation(right.rotation);
let leftDirection = worldBearing(left, leftInverse, leftPixel);
let rightDirection = worldBearing(right, rightInverse, rightPixel);
if (!finiteTriangulationVector(leftDirection) || !finiteTriangulationVector(rightDirection) ||
    all(leftDirection == vec3<f32>(0.0)) || all(rightDirection == vec3<f32>(0.0))) {
  return;
}
let normal = cross(leftDirection, rightDirection);
let sineSquared = dot(normal, normal);
let sine = sqrt(sineSquared);
let angle = guardedAtan2(sine, abs(dot(leftDirection, rightDirection)));
diagnostics[destination + 6u] = angle;
if (sine <= ${getWGSLFloatLiteral(MINIMUM_SOLVABLE_SINE)}) { return; }

let leftCenter = leftInverse * -left.translation;`;

const MIDPOINT_SOLVE_BODY = /* wgsl */ `
let baseline = rightInverse * -right.translation - leftCenter;
let baselineScale = maximumComponentMagnitude(baseline);
let scaledBaseline = baseline / baselineScale;
// Cross the closest-line equation with each bearing to eliminate the other line parameter.
// A separation along the common normal vanishes after taking the dot product with normal.
let leftDistance = dot(cross(scaledBaseline, rightDirection), normal) / sineSquared;
let rightDistance = dot(cross(scaledBaseline, leftDirection), normal) / sineSquared;
let localPoint =
  (0.5 * (leftDistance * leftDirection + rightDistance * rightDirection + scaledBaseline)) *
  baselineScale;
let worldPoint = leftCenter + localPoint;
if (!finiteTriangulationVector(localPoint) || !finiteTriangulationVector(worldPoint)) { return; }`;

const STORE_WORLD_POINT_BODY = /* wgsl */ `

diagnostics[destination] = worldPoint.x;
diagnostics[destination + 1u] = worldPoint.y;
diagnostics[destination + 2u] = worldPoint.z;
`;

export const TRIANGULATE_BODY =
  TRIANGULATION_INPUT_BODY + MIDPOINT_SOLVE_BODY + STORE_WORLD_POINT_BODY;

export const TRIANGULATE_DLT_BODY = `${TRIANGULATION_INPUT_BODY}
let baseline = vec3<f32>(
  bitcast<f32>(pairState[pairStateOffset + BASELINE_X]),
  bitcast<f32>(pairState[pairStateOffset + BASELINE_Y]),
  bitcast<f32>(pairState[pairStateOffset + BASELINE_Z])
);
// Evaluate the Euclidean norm after scaling the baseline components into [-1, 1].
let baselineScale = maximumComponentMagnitude(baseline);
let scaledBaseline = baseline / baselineScale;
let scaledLength = length(scaledBaseline);
let baselineLength = baselineScale * scaledLength;
let halfBaseline = (0.5 * scaledBaseline) / scaledLength;
let result = solveNormalizedDlt(left, right, leftPixel, rightPixel, halfBaseline);
if (result.iterationLimitReached) {
  // Keep the approximate XYZ and camera diagnostics, but exclude this row from the seed.
  diagnostics[destination + 3u] = 1.0;
  atomicOr(&iterationLimit[iterationLimitOffset], 1u);
}
if (!finiteTriangulationVector(result.point)) { return; }
// Reconstruct world XYZ from a point centered between the cameras, in baseline units.
let worldPoint = leftCenter + (halfBaseline + result.point) * baselineLength;
if (!finiteTriangulationVector(worldPoint)) { return; }${STORE_WORLD_POINT_BODY}`;

export const EVALUATE_REPROJECTION_WGSL = /* wgsl */ `
${PAIR_STATE_WGSL}
${PINHOLE_WGSL}
${GET_NAN_WGSL}
const DIAGNOSTIC_WORDS = ${DIAGNOSTIC_WORDS}u;

fn pixelResidual(camera: TriangulationCamera, position: vec3<f32>, pixel: vec2<f32>) -> f32 {
  let missing = getNaN();
  if (!finiteTriangulationVector(position) || position.z == 0.0) { return missing; }
  let normalizedPixel = position.xy / position.z;
  let projected = camera.focalLength * normalizedPixel +
    vec2<f32>(camera.skew * normalizedPixel.y, 0.0) + camera.opticalCenter;
  let difference = projected - pixel;
  if (!isFiniteValue(difference.x) || !isFiniteValue(difference.y)) { return missing; }
  let scale = max(abs(difference.x), abs(difference.y));
  if (scale == 0.0) { return 0.0; }
  let residual = length(difference / scale) * scale;
  return select(missing, residual, isFiniteValue(residual));
}
`;

export const EVALUATE_REPROJECTION_BODY = /* wgsl */ `
validity[validityOffset + index] = 0u;
if (pairState[pairStateOffset + PAIR_READY] == 0u) { return; }
let destination = diagnosticsOffset + DIAGNOSTIC_WORDS * index;
// A separate dispatch reloads the same float32 coordinates the graph will publish. The
// camera-space tests include any precision loss from storing the reconstructed world coordinates.
let worldPoint = vec3<f32>(
  diagnostics[destination], diagnostics[destination + 1u], diagnostics[destination + 2u]
);
if (!finiteTriangulationVector(worldPoint)) { return; }

let observation = observationsOffset + index * 4u;
let leftPixel = vec2<f32>(observations[observation], observations[observation + 1u]);
let rightPixel = vec2<f32>(observations[observation + 2u], observations[observation + 3u]);
let left = loadTriangulationCamera(pairState[pairStateOffset + LEFT_CAMERA]);
let right = loadTriangulationCamera(pairState[pairStateOffset + RIGHT_CAMERA]);
let leftPosition = left.rotation * worldPoint + left.translation;
let rightPosition = right.rotation * worldPoint + right.translation;
let leftResidual = pixelResidual(left, leftPosition, leftPixel);
let rightResidual = pixelResidual(right, rightPosition, rightPixel);
let missing = getNaN();
diagnostics[destination + 4u] = select(missing, leftPosition.z, isFiniteValue(leftPosition.z));
diagnostics[destination + 5u] = select(missing, rightPosition.z, isFiniteValue(rightPosition.z));
diagnostics[destination + 7u] = leftResidual;
diagnostics[destination + 8u] = rightResidual;

let ids = featureIdsOffset + index * 2u;
let maximumResidual = parameters[parametersOffset + 1u];
let keep = diagnostics[destination + 3u] == 0.0 &&
  featureIds[ids] != MISSING_ROW && featureIds[ids + 1u] != MISSING_ROW &&
  leftPosition.z > 0.0 && rightPosition.z > 0.0 &&
  diagnostics[destination + 6u] >= parameters[parametersOffset] &&
  isFiniteValue(leftResidual) && isFiniteValue(rightResidual) &&
  leftResidual <= maximumResidual && rightResidual <= maximumResidual;
validity[validityOffset + index] = select(0u, 1u, keep);
`;
