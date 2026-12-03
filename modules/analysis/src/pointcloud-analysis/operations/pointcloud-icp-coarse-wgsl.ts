// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  POINT_CLOUD_ICP_HORN_MATRIX_WGSL,
  POINT_CLOUD_ICP_HORN_ROTATION_WGSL
} from './pointcloud-icp-horn-wgsl';

// At most 16 ordered samples per cloud, four source bases and 16^4 target tuples per base.
export const POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY = 16;
export const POINT_CLOUD_ICP_COARSE_BASE_CAPACITY = 4;
// Caller pose, then four determinant-positive sign choices of the ordered PCA axes.
export const POINT_CLOUD_ICP_COARSE_FRAME_POSE_COUNT = 5;

const COARSE_SAMPLE_WGSL = /* wgsl */ `
fn isFiniteCoarsePoint(point: vec3f) -> bool {
  return all((bitcast<vec3u>(point) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}
fn getCoarseMagnitude(point: vec3f) -> f32 {
  return max(abs(point.x), max(abs(point.y), abs(point.z)));
}
`;

export function getPointCloudICPCoarseFramesSource(
  sourceSampleCount: number,
  targetSampleCount: number
): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getSymmetricEigenWGSL(3)}
${COARSE_SAMPLE_WGSL}
fn readCloudSample(cloud: u32, row: u32) -> vec3f {
  if (cloud == 0u) { return readSourceSamples(row); }
  return readTargetSamples(row);
}
fn isPresentCloudSample(cloud: u32, row: u32) -> bool {
  return cloud == 0u || readTargetSampleRows(row) != 0xffffffffu;
}
fn writeCoarseFrame(cloud: u32) {
  let base = cloud * 4u;
  let sampleCount = select(${targetSampleCount}u, ${sourceSampleCount}u, cloud == 0u);
  // Zero axes mark an unusable frame, and overwrite a prior submission on every exit.
  for (var entry = 0u; entry < 4u; entry++) { writeFrames(base + entry, vec3f(0.0)); }
  var scale = 0.0;
  for (var row = 0u; row < ${POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY}u; row++) {
    if (row >= sampleCount) { break; }
    if (!isPresentCloudSample(cloud, row)) { continue; }
    let point = readCloudSample(cloud, row);
    if (isFiniteCoarsePoint(point)) { scale = max(scale, getCoarseMagnitude(point)); }
  }
  if (!(scale > 0.0)) { return; }
  var count = 0u;
  var center = vec3f(0.0);
  var covariance = mat3x3f();
  for (var row = 0u; row < ${POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY}u; row++) {
    if (row >= sampleCount) { break; }
    if (!isPresentCloudSample(cloud, row)) { continue; }
    let point = readCloudSample(cloud, row);
    if (!isFiniteCoarsePoint(point)) { continue; }
    let scaled = getPointCloudQuotient3(point, scale);
    count++;
    let difference = scaled - center;
    center += difference / f32(count);
    let updatedDifference = scaled - center;
    covariance += mat3x3f(
      difference * updatedDifference.x, difference * updatedDifference.y,
      difference * updatedDifference.z);
  }
  if (count < 3u || !isFiniteCoarsePoint(center * scale)) { return; }
  var matrix: array<f32, 9>;
  var vectors: array<f32, 9>;
  for (var row = 0u; row < 3u; row++) {
    for (var column = 0u; column <= row; column++) {
      matrix[row * 3u + column] = covariance[column][row];
    }
  }
  let decomposition = getSymmetricEigen_3(&matrix, &vectors, 3u, 8u, 1e-6);
  if (decomposition.status != 0u ||
      !(decomposition.values[1] > max(decomposition.values[2] * 1e-6, 1e-30))) { return; }
  let first = safeNormal(vec3f(vectors[2], vectors[5], vectors[8]));
  let second = vec3f(vectors[1], vectors[4], vectors[7]);
  let third = safeNormal(cross(first, second));
  writeFrames(base, center * scale);
  writeFrames(base + 1u, first);
  writeFrames(base + 2u, cross(third, first));
  writeFrames(base + 3u, third);
}
`;
}

export function getPointCloudICPCoarsePoseSource(
  sourceSampleCount: number,
  targetSampleCount: number,
  baseCount: number
): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getSymmetricEigenWGSL(4)}
${COARSE_SAMPLE_WGSL}
struct CoarsePose {
  rotation: mat3x3f,
  translation: vec3f,
  valid: bool,
}
fn getInitialCoarsePose() -> CoarsePose {
  return CoarsePose(
    mat3x3f(vec3f(readInitialState(0u), readInitialState(1u), readInitialState(2u)),
            vec3f(readInitialState(4u), readInitialState(5u), readInitialState(6u)),
            vec3f(readInitialState(8u), readInitialState(9u), readInitialState(10u))),
    vec3f(readInitialState(12u), readInitialState(13u), readInitialState(14u)), true);
}
fn getPrincipalCoarsePose(choice: u32) -> CoarsePose {
  let sourceAxes = mat3x3f(readFrames(1u), readFrames(2u), readFrames(3u));
  let targetAxes = mat3x3f(readFrames(5u), readFrames(6u), readFrames(7u));
  if (!(dot(sourceAxes[2], sourceAxes[2]) > 0.5 && dot(targetAxes[2], targetAxes[2]) > 0.5)) {
    return CoarsePose();
  }
  let firstSign = select(1.0, -1.0, (choice & 1u) != 0u);
  let secondSign = select(1.0, -1.0, (choice & 2u) != 0u);
  let signedAxes = mat3x3f(targetAxes[0] * firstSign, targetAxes[1] * secondSign,
                          targetAxes[2] * firstSign * secondSign);
  let rotation = signedAxes * transpose(sourceAxes);
  let translation = readFrames(4u) - rotation * readFrames(0u);
  return CoarsePose(rotation, translation, isFiniteCoarsePoint(translation));
}
fn getFourPointCoarsePose(hypothesis: u32, maximumDistance: f32) -> CoarsePose {
  let targetCount = ${targetSampleCount}u;
  let tupleCount = targetCount * targetCount * targetCount * targetCount;
  let tuple = hypothesis % tupleCount;
  let firstTargetRow = tuple % targetCount;
  let secondTargetRow = (tuple / targetCount) % targetCount;
  let thirdTargetRow = (tuple / (targetCount * targetCount)) % targetCount;
  let fourthTargetRow = tuple / (targetCount * targetCount * targetCount);
  if (firstTargetRow == secondTargetRow || firstTargetRow == thirdTargetRow ||
      firstTargetRow == fourthTargetRow || secondTargetRow == thirdTargetRow ||
      secondTargetRow == fourthTargetRow || thirdTargetRow == fourthTargetRow) {
    return CoarsePose();
  }
  let targetRows = vec4u(readTargetSampleRows(firstTargetRow), readTargetSampleRows(secondTargetRow),
                         readTargetSampleRows(thirdTargetRow), readTargetSampleRows(fourthTargetRow));
  if (any(targetRows == vec4u(0xffffffffu))) { return CoarsePose(); }
  let sourceCount = ${sourceSampleCount}u;
  let firstSourceRow = (hypothesis / tupleCount) * sourceCount / ${Math.max(baseCount, 1)}u;
  var sourceBase = array<vec3f, 4>(readSourceSamples(firstSourceRow),
    readSourceSamples((firstSourceRow + 1u) % sourceCount),
    readSourceSamples((firstSourceRow + 2u) % sourceCount),
    readSourceSamples((firstSourceRow + 3u) % sourceCount));
  var targetBase = array<vec3f, 4>(readTargetSamples(firstTargetRow), readTargetSamples(secondTargetRow),
    readTargetSamples(thirdTargetRow), readTargetSamples(fourthTargetRow));
  var sourceCenter = vec3f(0.0);
  var targetCenter = vec3f(0.0);
  for (var row = 0u; row < 4u; row++) {
    if (!isFiniteCoarsePoint(sourceBase[row]) || !isFiniteCoarsePoint(targetBase[row])) {
      return CoarsePose();
    }
    sourceCenter += sourceBase[row] * 0.25;
    targetCenter += targetBase[row] * 0.25;
  }
  var scale = 0.0;
  for (var row = 0u; row < 4u; row++) {
    sourceBase[row] -= sourceCenter;
    targetBase[row] -= targetCenter;
    if (!isFiniteCoarsePoint(sourceBase[row]) || !isFiniteCoarsePoint(targetBase[row])) {
      return CoarsePose();
    }
    scale = max(scale, max(getCoarseMagnitude(sourceBase[row]), getCoarseMagnitude(targetBase[row])));
  }
  if (!(scale > 0.0)) { return CoarsePose(); }
  // Each normalized coordinate is at most one in magnitude. No relevant normalized residual
  // exceeds four for a fit that passes the corresponding six-edge congruence check.
  var radius = 4.0;
  if (scale > maximumDistance * 0.25) {
    radius = getScaledQuotient(maximumDistance, scale, 1.0, 0);
  }
  for (var row = 0u; row < 4u; row++) {
    sourceBase[row] = getPointCloudQuotient3(sourceBase[row], scale);
    targetBase[row] = getPointCloudQuotient3(targetBase[row], scale);
  }
  // If each corresponding point is within radius, the difference of any two edge lengths
  // is at most twice radius by the triangle inequality.
  for (var firstRow = 0u; firstRow < 4u; firstRow++) {
    for (var secondRow = firstRow + 1u; secondRow < 4u; secondRow++) {
      let sourceLength = distance(sourceBase[firstRow], sourceBase[secondRow]);
      let targetLength = distance(targetBase[firstRow], targetBase[secondRow]);
      if (abs(sourceLength - targetLength) > 2.0 * radius) { return CoarsePose(); }
    }
  }
  var covariance = mat3x3f();
  for (var row = 0u; row < 4u; row++) {
    covariance += mat3x3f(sourceBase[row] * targetBase[row].x, sourceBase[row] * targetBase[row].y,
                          sourceBase[row] * targetBase[row].z);
  }
  ${POINT_CLOUD_ICP_HORN_MATRIX_WGSL}
  let largest = decomposition.values[3];
  if (decomposition.status != 0u ||
      !(largest - decomposition.values[2] > max(abs(largest) * 1e-6, 1e-30))) {
    return CoarsePose();
  }
  ${POINT_CLOUD_ICP_HORN_ROTATION_WGSL}
  // Reject reflected or loosely congruent tuples that the proper rigid fit places outside tolerance.
  for (var row = 0u; row < 4u; row++) {
    let residual = deltaRotation * sourceBase[row] - targetBase[row];
    if (!(dot(residual, residual) <= radius * radius)) { return CoarsePose(); }
  }
  let translation = targetCenter - deltaRotation * sourceCenter;
  return CoarsePose(deltaRotation, translation, isFiniteCoarsePoint(translation));
}
fn getCoarsePose(hypothesis: u32, maximumDistance: f32) -> CoarsePose {
  if (hypothesis == 0u) { return getInitialCoarsePose(); }
  if (hypothesis < ${POINT_CLOUD_ICP_COARSE_FRAME_POSE_COUNT}u) {
    return getPrincipalCoarsePose(hypothesis - 1u);
  }
  return getFourPointCoarsePose(hypothesis - ${POINT_CLOUD_ICP_COARSE_FRAME_POSE_COUNT}u, maximumDistance);
}
`;
}

export function getPointCloudICPCoarseScoreSource(
  sourceSampleCount: number,
  targetSampleCount: number,
  maximumDistance: string,
  maximumDistanceSquared: string,
  weightExpression: string,
  pointToPlane: boolean
): string {
  return /* wgsl */ `
let maximumDistance = ${maximumDistance};
let maximumDistanceSquared = ${maximumDistanceSquared};
var score = 0xffffffffu;
// A packed, supported maximumDistance has a finite positive float32 square and a finite reciprocal.
if (!isFiniteValue(maximumDistance) || !(maximumDistance >= 0x1p-126)) {
  writeScores(index, score);
  return;
}
let pose = getCoarsePose(index, maximumDistance);
if (pose.valid) {
  var count = 0u;
  var squaredError = 0.0;
  for (var row = 0u; row < ${POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY}u; row++) {
    if (row >= ${sourceSampleCount}u) { break; }
    let sourcePoint = readSourceSamples(row);
    if (!isFiniteCoarsePoint(sourcePoint)) { continue; }
    let position = pose.rotation * sourcePoint + pose.translation;
    if (!isFiniteCoarsePoint(position)) { continue; }
    var nearest = vec3f(0.0);
    var nearestId = 0xffffffffu;
    var distanceSquared = maximumDistanceSquared;
    for (var referenceRow = 0u; referenceRow < ${POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY}u; referenceRow++) {
      if (referenceRow >= ${targetSampleCount}u) { break; }
      let candidate = readTargetSampleRows(referenceRow);
      if (candidate == 0xffffffffu) { continue; }
      let point = readTargetSamples(referenceRow);
      let difference = point - position;
      if (!isFiniteCoarsePoint(difference)) { continue; }
      let distance = dot(difference, difference);
      if (!isPointCloudICPPairWithinCutoff(
          point, position, distance, maximumDistance, maximumDistanceSquared)) { continue; }
      if (!isPreferredPointCloudICPPair(
          point, position, distance, candidate, nearest, distanceSquared, nearestId)) { continue; }
      nearest = point;
      nearestId = candidate;
      distanceSquared = distance;
    }
    if (nearestId == 0xffffffffu || !(${weightExpression} > 0.0)) { continue; }
    ${
      pointToPlane
        ? `let normal = safeNormal(readTargetNormals(nearestId));
    if (!(dot(normal, normal) > 0.5)) { continue; }`
        : ''
    }
    let normalized = (nearest - position) / maximumDistance;
    count++;
    squaredError += min(1.0, dot(normalized, normalized));
  }
  // Five high bits sort by descending support; the low 27 sort by nonnegative error.
  // Drop five mantissa bits to keep both fields in a single uint32 reduction key.
  if (count >= ${pointToPlane ? 6 : 3}u) {
    score = ((${POINT_CLOUD_ICP_COARSE_SAMPLE_CAPACITY}u - count) << 27u) |
      (bitcast<u32>(squaredError) >> 5u);
  }
}
writeScores(index, score);
`;
}
