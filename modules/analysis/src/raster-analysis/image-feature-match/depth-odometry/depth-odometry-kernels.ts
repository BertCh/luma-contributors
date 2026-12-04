// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  HORN_MATRIX_WGSL,
  HORN_ROTATION_WGSL
} from '../../../analysis-core/kernels/horn-rotation-wgsl';
import {getSymmetricEigenWGSL} from '../../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {
  DEPTH_ODOMETRY_MAXIMUM_COORDINATE,
  DEPTH_ODOMETRY_MINIMUM_COVARIANCE_NORM,
  DEPTH_ODOMETRY_MINIMUM_FOCAL_LENGTH,
  DEPTH_ODOMETRY_MINIMUM_INLIER_RADIUS,
  DEPTH_ODOMETRY_MINIMUM_VOLUME_RATIO,
  DEPTH_ODOMETRY_MOMENT_LENGTH,
  DEPTH_ODOMETRY_RIGID_TOLERANCE
} from './depth-odometry-parameters';

// Translation ceiling for the composed path and the known pose. It keeps drift norms finite.
const MAXIMUM_PATH_TRANSLATION = 1e12;

const FINITE_VECTOR =
  IS_FINITE_VALUE_WGSL +
  /* wgsl */ `
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;

const MOMENT = /* wgsl */ `
struct MatchMoment {
  count: f32,
  firstMean: vec3f,
  secondMean: vec3f,
  crossCovariance: mat3x3f,
}
`;

// Storage uses flat words without the padding of a WGSL storage struct.
export function getDepthOdometryMomentReadSource(binding: string): string {
  return (
    MOMENT +
    /* wgsl */ `
fn readMoment(row: u32) -> MatchMoment {
  let base = ${binding}Offset + row * ${DEPTH_ODOMETRY_MOMENT_LENGTH}u;
  return MatchMoment(
    ${binding}[base],
    vec3f(${binding}[base + 1u], ${binding}[base + 2u], ${binding}[base + 3u]),
    vec3f(${binding}[base + 4u], ${binding}[base + 5u], ${binding}[base + 6u]),
    mat3x3f(
      vec3f(${binding}[base + 7u], ${binding}[base + 8u], ${binding}[base + 9u]),
      vec3f(${binding}[base + 10u], ${binding}[base + 11u], ${binding}[base + 12u]),
      vec3f(${binding}[base + 13u], ${binding}[base + 14u], ${binding}[base + 15u])
    )
  );
}
`
  );
}

export const DEPTH_ODOMETRY_MOMENT_WRITE = /* wgsl */ `
fn writeMoment(row: u32, moment: MatchMoment) {
  let base = momentOutputOffset + row * ${DEPTH_ODOMETRY_MOMENT_LENGTH}u;
  momentOutput[base] = moment.count;
  for (var axis = 0u; axis < 3u; axis++) {
    momentOutput[base + 1u + axis] = moment.firstMean[axis];
    momentOutput[base + 4u + axis] = moment.secondMean[axis];
    for (var component = 0u; component < 3u; component++) {
      momentOutput[base + 7u + 3u * axis + component] = moment.crossCovariance[axis][component];
    }
  }
}
`;

export const DEPTH_ODOMETRY_LIFT_DECLARATIONS = FINITE_VECTOR;

export function getDepthOdometryLiftBody(
  width: number,
  height: number,
  pointCount: number,
  intrinsicsOffset: number,
  hasMask: boolean
): string {
  return /* wgsl */ `
let base = liftedOffset + index * 4u;
lifted[base + 3u] = 0.0;
if (index >= matchHeader[matchHeaderOffset]) { return; }
let pointRow = pointRows[pointRowsOffset + index];
if (pointRow >= ${pointCount}u) { return; }
let coordinateBase = coordinatesOffset + pointRow * 2u;
let pixel = vec2f(coordinates[coordinateBase], coordinates[coordinateBase + 1u]);
if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return; }
let lowerPixel = floor(pixel);
let nearest = lowerPixel + select(vec2f(0.0), vec2f(1.0), pixel - lowerPixel >= vec2f(0.5));
if (any(nearest < vec2f(0.0)) || any(nearest >= vec2f(${width}.0, ${height}.0))) { return; }
let depthIndex = u32(nearest.y) * ${width}u + u32(nearest.x);
${hasMask ? 'if (depthMask[depthMaskOffset + depthIndex] == 0u) { return; }' : ''}
let depth = depthValues[depthValuesOffset + depthIndex];
if (!isFiniteValue(depth) || depth <= 0.0 || depth > ${DEPTH_ODOMETRY_MAXIMUM_COORDINATE}.0) { return; }
let cameraBase = parametersOffset + ${intrinsicsOffset}u;
let focalLength = vec2f(parameters[cameraBase], parameters[cameraBase + 1u]);
let principalPoint = vec2f(parameters[cameraBase + 2u], parameters[cameraBase + 3u]);
if (!finiteVector(vec3f(focalLength, principalPoint.x)) || !isFiniteValue(principalPoint.y) ||
    any(focalLength < vec2f(${DEPTH_ODOMETRY_MINIMUM_FOCAL_LENGTH})) ||
    any(focalLength > vec2f(${DEPTH_ODOMETRY_MAXIMUM_COORDINATE}.0)) ||
    any(abs(principalPoint) > vec2f(${DEPTH_ODOMETRY_MAXIMUM_COORDINATE}.0))) { return; }
let point = vec3f(((pixel - principalPoint) / focalLength) * depth, depth);
if (!finiteVector(point) || any(abs(point) > vec3f(${DEPTH_ODOMETRY_MAXIMUM_COORDINATE}.0))) { return; }
lifted[base] = point.x;
lifted[base + 1u] = point.y;
lifted[base + 2u] = point.z;
lifted[base + 3u] = 1.0;
`;
}

const POSE = /* wgsl */ `
struct CameraPose {
  rotation: mat3x3f,
  translation: vec3f,
}
`;

const RIGID_POSE = /* wgsl */ `
fn isRigid(pose: CameraPose) -> bool {
  if (!finiteVector(pose.translation) || any(abs(pose.translation) > vec3f(${MAXIMUM_PATH_TRANSLATION}.0))) {
    return false;
  }
  let rotation = pose.rotation;
  if (!finiteVector(rotation[0]) || !finiteVector(rotation[1]) || !finiteVector(rotation[2]) ||
      any(abs(rotation[0]) > vec3f(2.0)) || any(abs(rotation[1]) > vec3f(2.0)) ||
      any(abs(rotation[2]) > vec3f(2.0))) { return false; }
  let gram = transpose(rotation) * rotation;
  let tolerance = vec3f(${DEPTH_ODOMETRY_RIGID_TOLERANCE});
  return all(abs(gram[0] - vec3f(1.0, 0.0, 0.0)) <= tolerance) &&
    all(abs(gram[1] - vec3f(0.0, 1.0, 0.0)) <= tolerance) &&
    all(abs(gram[2] - vec3f(0.0, 0.0, 1.0)) <= tolerance) &&
    determinant(rotation) > 0.0;
}
`;

const PROJECT_ROTATION = /* wgsl */ `
fn refineRotation(rotation: mat3x3f) -> mat3x3f {
  let tripleIdentity = mat3x3f(vec3f(3.0, 0.0, 0.0), vec3f(0.0, 3.0, 0.0), vec3f(0.0, 0.0, 3.0));
  return 0.5 * rotation * (tripleIdentity - transpose(rotation) * rotation);
}

fn projectRotation(rotation: mat3x3f) -> mat3x3f {
  // Two polar refinements reduce the accepted Gram error to float32 roundoff.
  return refineRotation(refineRotation(rotation));
}
`;

function getPoseReadSource(name: string, binding: string): string {
  const read = (index: number) => `${binding}[base + ${index}u]`;
  return /* wgsl */ `
fn ${name}() -> CameraPose {
  let base = ${binding}Offset;
  return CameraPose(
    mat3x3f(
      vec3f(${read(0)}, ${read(4)}, ${read(8)}),
      vec3f(${read(1)}, ${read(5)}, ${read(9)}),
      vec3f(${read(2)}, ${read(6)}, ${read(10)})
    ),
    vec3f(${read(3)}, ${read(7)}, ${read(11)})
  );
}
`;
}

function getPoseWriteSource(name: string, binding: string): string {
  return /* wgsl */ `
fn ${name}(pose: CameraPose, usable: bool) {
  for (var row = 0u; row < 3u; row++) {
    let base = ${binding}Offset + 4u * row;
    for (var column = 0u; column < 3u; column++) {
      ${binding}[base + column] = select(getNaN(), pose.rotation[column][row], usable);
    }
    ${binding}[base + 3u] = select(getNaN(), pose.translation[row], usable);
  }
}
`;
}

export function getDepthOdometryLeafDeclarations(hasFit: boolean): string {
  return (
    MOMENT +
    DEPTH_ODOMETRY_MOMENT_WRITE +
    (hasFit ? POSE + FINITE_VECTOR + getPoseReadSource('readFit', 'fit') : '')
  );
}

export function getDepthOdometryLeafBody(hasFit: boolean): string {
  return /* wgsl */ `
var moment: MatchMoment;
let firstBase = firstLiftedOffset + 4u * index;
let secondBase = secondLiftedOffset + 4u * index;
if (firstLifted[firstBase + 3u] == 1.0 && secondLifted[secondBase + 3u] == 1.0) {
  let firstPoint = vec3f(firstLifted[firstBase], firstLifted[firstBase + 1u], firstLifted[firstBase + 2u]);
  let secondPoint = vec3f(secondLifted[secondBase], secondLifted[secondBase + 1u], secondLifted[secondBase + 2u]);
  ${
    hasFit
      ? /* wgsl */ `
  var accepted = false;
  let radius = parameters[parametersOffset + 8u];
  if (fit[fitOffset + 12u] == 1.0 && isFiniteValue(radius) &&
      radius >= ${DEPTH_ODOMETRY_MINIMUM_INLIER_RADIUS} && radius <= ${DEPTH_ODOMETRY_MAXIMUM_COORDINATE}.0) {
    let pose = readFit();
    let residual = pose.rotation * firstPoint + pose.translation - secondPoint;
    accepted = dot(residual, residual) <= radius * radius;
  }
  `
      : 'let accepted = true;'
  }
  if (accepted) {
    moment.count = 1.0;
    moment.firstMean = firstPoint;
    moment.secondMean = secondPoint;
  }
}
writeMoment(index, moment);
`;
}

export function getDepthOdometryMergeBody(inputRows: number): string {
  return /* wgsl */ `
let left = readMoment(index * 2u);
var merged = left;
if (index * 2u + 1u < ${inputRows}u) {
  let right = readMoment(index * 2u + 1u);
  if (left.count == 0.0) {
    merged = right;
  } else if (right.count > 0.0) {
    let total = left.count + right.count;
    let fraction = right.count / total;
    let firstDelta = right.firstMean - left.firstMean;
    let secondDelta = right.secondMean - left.secondMean;
    // Parallel-axis cross term. Column j is source delta times second-camera delta j.
    let crossTerm = mat3x3f(firstDelta * secondDelta.x, firstDelta * secondDelta.y, firstDelta * secondDelta.z);
    merged = MatchMoment(
      total,
      left.firstMean + fraction * firstDelta,
      left.secondMean + fraction * secondDelta,
      left.crossCovariance + right.crossCovariance + (left.count * fraction) * crossTerm
    );
  }
}
writeMoment(index, merged);
`;
}

const FULL_RANK = /* wgsl */ `
fn normalizedCovariance(covariance: mat3x3f, count: f32) -> mat3x3f {
  // Scale only for safe evaluation of the norm. This factor cancels in the normalized result.
  let magnitudes = max(abs(covariance[0]), max(abs(covariance[1]), abs(covariance[2])));
  let scale = max(magnitudes.x, max(magnitudes.y, magnitudes.z));
  // The Frobenius norm is at most three times the largest entry magnitude.
  let minimumNorm = count * ${DEPTH_ODOMETRY_MINIMUM_COVARIANCE_NORM};
  if (!(scale >= minimumNorm / 3.0) || !isFiniteValue(scale)) { return mat3x3f(); }
  let scaled = mat3x3f(covariance[0] / scale, covariance[1] / scale, covariance[2] / scale);
  let norm = sqrt(dot(scaled[0], scaled[0]) + dot(scaled[1], scaled[1]) + dot(scaled[2], scaled[2]));
  if (!(scale * norm >= minimumNorm)) { return mat3x3f(); }
  return scaled * (1.0 / norm);
}

fn hasVolume(covariance: mat3x3f) -> bool {
  let volume = determinant(covariance);
  return isFiniteValue(volume) && abs(volume) > ${DEPTH_ODOMETRY_MINIMUM_VOLUME_RATIO};
}
`;

export const DEPTH_ODOMETRY_FIT_DECLARATIONS =
  FINITE_VECTOR +
  GET_NAN_WGSL +
  POSE +
  RIGID_POSE +
  FULL_RANK +
  getSymmetricEigenWGSL(4) +
  getDepthOdometryMomentReadSource('momentInput') +
  getPoseWriteSource('writeFit', 'fit');

export const DEPTH_ODOMETRY_FIT_BODY = /* wgsl */ `
let moment = readMoment(0u);
fit[fitOffset + 12u] = 0.0;
fit[fitOffset + 13u] = moment.count;
if (moment.count < 4.0) { return; }
let covariance = normalizedCovariance(moment.crossCovariance, moment.count);
if (!hasVolume(covariance)) { return; }
${HORN_MATRIX_WGSL}
if (decomposition.status != 0u) { return; }
let largest = decomposition.values[3];
let runnerUp = decomposition.values[2];
if (!(largest - runnerUp > abs(largest) * 1e-6)) { return; }
${HORN_ROTATION_WGSL}
let pose = CameraPose(deltaRotation, moment.secondMean - deltaRotation * moment.firstMean);
if (!isRigid(pose)) { return; }
writeFit(pose, true);
fit[fitOffset + 12u] = 1.0;
`;

export const DEPTH_ODOMETRY_RELATIVE_DECLARATIONS =
  FINITE_VECTOR +
  GET_NAN_WGSL +
  POSE +
  FULL_RANK +
  getDepthOdometryMomentReadSource('momentInput') +
  getPoseReadSource('readFit', 'fit') +
  getPoseWriteSource('writeRelative', 'relativeTransform');

export const DEPTH_ODOMETRY_RELATIVE_BODY = /* wgsl */ `
let moment = readMoment(0u);
let usable = fit[fitOffset + 12u] == 1.0 && moment.count >= 4.0 &&
  hasVolume(normalizedCovariance(moment.crossCovariance, moment.count));
var pose: CameraPose;
if (usable) { pose = readFit(); }
writeRelative(pose, usable);
relativeValidity[relativeValidityOffset] = u32(usable);
inlierCount[inlierCountOffset] = select(0u, u32(moment.count), usable);
`;

export function getDepthOdometryPathDeclarations(hasPrevious: boolean): string {
  return (
    FINITE_VECTOR +
    GET_NAN_WGSL +
    POSE +
    RIGID_POSE +
    PROJECT_ROTATION +
    getPoseReadSource('readRelative', 'relativeTransform') +
    getPoseWriteSource('writePath', 'pathTransform') +
    (hasPrevious ? getPoseReadSource('readPrevious', 'previousTransform') : '')
  );
}

export function getDepthOdometryPathBody(hasPrevious: boolean, hasDrift: boolean): string {
  return /* wgsl */ `
var usable = relativeValidity[relativeValidityOffset] != 0u;
var result: CameraPose;
if (usable) {
  let relative = readRelative();
  ${
    hasPrevious
      ? /* wgsl */ `
  usable = previousValidity[previousValidityOffset] != 0u;
  if (usable) {
    let previous = readPrevious();
    usable = isRigid(previous);
    if (usable) {
      let previousRotation = projectRotation(previous.rotation);
      result = CameraPose(
        relative.rotation * previousRotation,
        relative.rotation * previous.translation + relative.translation
      );
    }
  }
  `
      : 'result = relative;'
  }
  if (usable) {
    result.rotation = projectRotation(result.rotation);
    usable = isRigid(result);
  }
}
writePath(result, usable);
pathValidity[pathValidityOffset] = u32(usable);
${hasDrift ? '' : 'complete[completeOffset] = u32(usable);'}
`;
}

export const DEPTH_ODOMETRY_DRIFT_DECLARATIONS =
  FINITE_VECTOR +
  GET_NAN_WGSL +
  POSE +
  RIGID_POSE +
  PROJECT_ROTATION +
  GUARDED_ATAN2_WGSL +
  getPoseReadSource('readPath', 'pathTransform') +
  getPoseReadSource('readKnown', 'knownTransform');

export const DEPTH_ODOMETRY_DRIFT_BODY = /* wgsl */ `
var usable = pathValidity[pathValidityOffset] != 0u;
var distance = getNaN();
var angle = getNaN();
if (usable) {
  let known = readKnown();
  usable = isRigid(known);
  if (usable) {
    let estimated = readPath();
    let knownRotation = projectRotation(known.rotation);
    let estimatedCenter = -(transpose(estimated.rotation) * estimated.translation);
    let knownCenter = -(transpose(knownRotation) * known.translation);
    distance = length(estimatedCenter - knownCenter);
    let difference = transpose(knownRotation) * estimated.rotation;
    let cosine = clamp(0.5 * (difference[0][0] + difference[1][1] + difference[2][2] - 1.0), -1.0, 1.0);
    let sine = clamp(0.5 * length(vec3f(
      difference[1][2] - difference[2][1],
      difference[2][0] - difference[0][2],
      difference[0][1] - difference[1][0]
    )), 0.0, 1.0);
    angle = guardedAtan2(sine, cosine);
  }
}
driftValues[driftValuesOffset] = distance;
driftValues[driftValuesOffset + 1u] = angle;
driftValidity[driftValidityOffset] = u32(usable);
complete[completeOffset] = u32(usable);
`;
