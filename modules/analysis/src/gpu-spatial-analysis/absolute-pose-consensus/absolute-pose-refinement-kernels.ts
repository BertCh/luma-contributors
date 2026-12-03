// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {ABSOLUTE_POSE_HORN_WGSL} from './absolute-pose-minimal-kernels';

// Three rotation and three translation parameters, plus one log focal scale for DLT.
const POSE_CAMERA_MAXIMUM_PARAMETER_COUNT = 7;

export const POSE_READ_SCALE_WGSL = /* wgsl */ `
fn readRefinementScale(component: u32) -> f32 {
  return max(refinementScales[refinementScalesOffset + component], 0x1p-126);
}
`;

export const POSE_CAMERA_DEPTH_STATISTIC_WGSL = /* wgsl */ `
fn getCameraDepthStatistic(
  camera: PoseParameters, pose: PoseModel, anchor: PoseModel, phase: u32,
  correspondenceRow: PoseCorrespondence
) -> f32 {
  let point = pose.rotation * correspondenceRow.sourcePoint + pose.translation;
  let residual = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!residual.projectable) { return 0.0; }
  if (phase == FINAL_PHASE) {
    if (!isPoseInlier(getPoseSquaredError(camera, anchor, correspondenceRow), camera.thresholdSquared)) { return 0.0; }
  } else if (all(abs(residual.difference) > vec2f(sqrt(camera.thresholdSquared)))) {
    return 0.0;
  }
  return point.z;
}
`;

export const POSE_CAMERA_STATISTIC_WGSL = /* wgsl */ `
fn getCameraStatistic(
  component: u32, camera: PoseParameters, pose: PoseModel, anchor: PoseModel, phase: u32,
  correspondenceRow: PoseCorrespondence
) -> f32 {
  let rotated = pose.rotation * correspondenceRow.sourcePoint;
  let point = rotated + pose.translation;
  if (!(point.z > 0.0)) { return 0.0; }
  let focal = camera.focalLength * pose.focalScale;
  let projected = (point.xy / point.z) * focal;
  let sample = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!sample.projectable) { return 0.0; }
  let residual = sample.difference;
  let squaredError = residual * residual;
  var weight = select(vec2f(0.0), vec2f(1.0), squaredError <= vec2f(camera.thresholdSquared));
  if (phase == FINAL_PHASE) {
    if (!(isPoseInlier(getPoseSquaredError(camera, anchor, correspondenceRow), camera.thresholdSquared))) { return 0.0; }
    let scaleSquared = 0.25 * camera.thresholdSquared;
    weight = vec2f(1.0) / (vec2f(1.0) + squaredError / scaleSquared);
  }
  if (all(weight == vec2f(0.0))) { return 0.0; }
  // Differentiate in units of the current depth scale before forming products for JᵀWJ.
  let direction = rotated / point.z;
  let depthRatio = readRefinementScale(0u) / point.z;
  let derivative = array<vec2f, 7>(
    vec2f(-projected.x * direction.y, -projected.y * direction.y - focal.y * direction.z),
    vec2f(focal.x * direction.z + projected.x * direction.x, projected.y * direction.x),
    vec2f(-focal.x * direction.y, focal.y * direction.x),
    vec2f(focal.x * depthRatio, 0.0), vec2f(0.0, focal.y * depthRatio),
    -projected * depthRatio, projected
  );
  let weightedComponents = weight > vec2f(0.0);
  // Dense symmetric lower triangle, then the gradient.
  if (component >= 28u) {
    return dot(weight * residual, select(vec2f(0.0), derivative[component - 28u], weightedComponents));
  }
  var row = 0u;
  var column = component;
  for (var width = 1u; column >= width && width < 7u; width++) {
    row++;
    column -= width;
  }
  let first = select(vec2f(0.0), derivative[row], weightedComponents);
  let second = select(vec2f(0.0), derivative[column], weightedComponents);
  return dot(weight * first, second);
}
`;

export const POSE_RIGID_CENTER_STATISTIC_WGSL = /* wgsl */ `
fn getRigidCenterStatistic(component: u32, correspondenceRow: PoseCorrespondence) -> f32 {
  if (component == 0u) { return 1.0; }
  if (component <= 3u) { return correspondenceRow.sourcePoint[component - 1u] / readRefinementScale(0u); }
  return correspondenceRow.targetPoint[component - 4u] / readRefinementScale(1u);
}
`;

export const POSE_RIGID_CENTERS_WGSL = /* wgsl */ `
struct PoseRigidCenters {
  count: f32,
  sourceMean: vec3f,
  targetMean: vec3f,
}
fn readRigidCenters() -> PoseRigidCenters {
  let count = centerSums[centerSumsOffset];
  let sourceMean = vec3f(centerSums[centerSumsOffset + 1u], centerSums[centerSumsOffset + 2u], centerSums[centerSumsOffset + 3u]) / max(count, 1.0);
  let targetMean = vec3f(centerSums[centerSumsOffset + 4u], centerSums[centerSumsOffset + 5u], centerSums[centerSumsOffset + 6u]) / max(count, 1.0);
  return PoseRigidCenters(count, sourceMean, targetMean);
}
`;

export const POSE_RIGID_COVARIANCE_STATISTIC_WGSL = /* wgsl */ `
${POSE_RIGID_CENTERS_WGSL}
fn getRigidCovarianceStatistic(component: u32, correspondenceRow: PoseCorrespondence) -> f32 {
  let centers = readRigidCenters();
  let sourceLocal = correspondenceRow.sourcePoint / readRefinementScale(0u) - centers.sourceMean;
  let targetLocal = correspondenceRow.targetPoint / readRefinementScale(1u) - centers.targetMean;
  return sourceLocal[component % 3u] * targetLocal[component / 3u];
}
`;

export const POSE_CAMERA_PROPOSAL_WGSL = /* wgsl */ `
${getDenseCholeskyWGSL(POSE_CAMERA_MAXIMUM_PARAMETER_COUNT)}

fn poseRodrigues(delta: vec3f) -> mat3x3f {
  let angleSquared = dot(delta, delta);
  let angle = sqrt(angleSquared);
  var first = 1.0 - angleSquared / 6.0;
  var second = 0.5 - angleSquared / 24.0;
  if (angle > 0.01) {
    first = sin(angle) / angle;
    let halfSine = sin(angle * 0.5);
    second = 2.0 * halfSine * halfSine / angleSquared;
  }
  let skew = mat3x3f(vec3f(0.0, delta.z, -delta.y), vec3f(-delta.z, 0.0, delta.x), vec3f(delta.y, -delta.x, 0.0));
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  return identity + first * skew + second * (skew * skew);
}

fn proposeCamera(camera: PoseParameters, pose: PoseModel, damping: f32) -> PoseModel {
  var normal: array<f32, ${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT ** 2}>;
  var delta: array<f32, ${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}>;
  let freeFocal = MODE == 2u && camera.focalScaleRange.x < camera.focalScaleRange.y;
  let size = select(${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT - 1}u, ${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}u, freeFocal);
  for (var row = 0u; row < size; row++) {
    for (var column = 0u; column <= row; column++) {
      normal[row * ${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}u + column] = foldedStatistics[foldedStatisticsOffset + row * (row + 1u) / 2u + column];
    }
    let diagonal = row * ${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}u + row;
    normal[diagonal] += damping * max(normal[diagonal], 1e-24);
    delta[row] = -foldedStatistics[foldedStatisticsOffset + 28u + row];
  }
  var factor = factorDenseCholesky_${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}(&normal, size, true, 1e-12);
  if (factor.status != 0u || !solveDenseCholesky_${POSE_CAMERA_MAXIMUM_PARAMETER_COUNT}(&normal, &factor, &delta)) {
    state[stateOffset + STEP] = bitcast<u32>(1e30);
    return PoseModel();
  }
  let angular = vec3f(delta[0], delta[1], delta[2]);
  let linear = vec3f(delta[3], delta[4], delta[5]);
  let focalScale = pose.focalScale * exp(delta[6]);
  state[stateOffset + STEP] = bitcast<u32>(max(max(length(angular), length(linear)), abs(delta[6])));
  if ((MODE == 2u && !usableFocalScale(camera, focalScale)) || length(angular) > 3.141593) { return PoseModel(); }
  return makePose(poseRodrigues(angular) * pose.rotation, pose.translation + linear * readRefinementScale(0u), focalScale);
}
`;

export const POSE_RIGID_PROPOSAL_WGSL = /* wgsl */ `
${ABSOLUTE_POSE_HORN_WGSL}
${POSE_RIGID_CENTERS_WGSL}

fn poseRigidStatistic(component: u32) -> f32 {
  return foldedStatistics[foldedStatisticsOffset + component];
}
fn proposeRigid(pose: PoseModel) -> PoseModel {
  let centers = readRigidCenters();
  if (!(centers.count >= 3.0)) { return PoseModel(); }
  let covariance = mat3x3f(
    vec3f(poseRigidStatistic(0u), poseRigidStatistic(1u), poseRigidStatistic(2u)),
    vec3f(poseRigidStatistic(3u), poseRigidStatistic(4u), poseRigidStatistic(5u)),
    vec3f(poseRigidStatistic(6u), poseRigidStatistic(7u), poseRigidStatistic(8u))
  );
  let candidate = poseFromCovariance(covariance, centers.sourceMean * readRefinementScale(0u),
    centers.targetMean * readRefinementScale(1u));
  let linear = candidate.translation - pose.translation;
  let linearScale = maxAbsPosePoint(linear);
  var linearStep = linearScale;
  if (linearScale > 0.0 && isFiniteValue(linearScale)) { linearStep *= length(linear / linearScale); }
  let step = linearStep +
    length(candidate.rotation[0] - pose.rotation[0]) + length(candidate.rotation[1] - pose.rotation[1]) +
    length(candidate.rotation[2] - pose.rotation[2]);
  state[stateOffset + STEP] = bitcast<u32>(step);
  return candidate;
}
`;
