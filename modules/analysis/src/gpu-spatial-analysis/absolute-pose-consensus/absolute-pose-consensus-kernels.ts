// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL
} from '../../analysis-core/kernels/sorted-segment-sums';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {MAXIMUM_ABSOLUTE_POSE_TOTAL_COST} from './absolute-pose-consensus-parameters';

export const POSE_MODEL_WORDS = 16;
export const POSE_STATE_WORDS = 9;

export const POSE_MODEL_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}

struct PoseModel {
  rotation: mat3x3f,
  translation: vec3f,
  focalScale: f32,
}

fn finitePosePoint(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z);
}

fn maxAbsPosePoint(point: vec3f) -> f32 {
  let magnitude = abs(point);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn makePose(rotation: mat3x3f, translation: vec3f, focalScale: f32) -> PoseModel {
  if (!finitePosePoint(rotation[0]) || !finitePosePoint(rotation[1]) || !finitePosePoint(rotation[2]) ||
      !finitePosePoint(translation) || !isFiniteValue(focalScale) || !(focalScale > 0.0)) { return PoseModel(); }
  return PoseModel(rotation, translation, focalScale);
}

fn packPoseComponent(model: PoseModel, component: u32) -> f32 {
  if (model.focalScale == 0.0) { return getNaN(); }
  if (component == 12u) { return model.focalScale; }
  let row = component / 4u;
  let column = component % 4u;
  if (column == 3u) { return model.translation[row]; }
  return model.rotation[column][row];
}

const CURRENT_MODEL = 0u;
const TRIAL_MODEL = 1u;
const ANCHOR_MODEL = 2u;
const INCUMBENT_MODEL = 3u;

const ITERATION = 0u;
const PHASE = 1u;
const INLIER_COUNT = 2u;
const TRUNCATED_COST = 3u;
const DAMPING = 4u;
const STEP = 5u;
const INCUMBENT_COUNT = 6u;
const INCUMBENT_COST = 7u;
const COMMIT_ROUND = 8u;

const LOCAL_PHASE = 0u;
const FINAL_PHASE = 1u;
const CONVERGED_PHASE = 2u;
const INVALID_PHASE = 3u;
`;

export const POSE_PARAMETERS_WGSL = /* wgsl */ `
struct PoseParameters {
  thresholdSquared: f32,
  tolerance: f32,
  focalLength: vec2f,
  principalPoint: vec2f,
  focalScaleRange: vec2f,
  seed: u32,
  scenario: u32,
  valid: bool,
}

fn usableFocalScale(camera: PoseParameters, scale: f32) -> bool {
  let focal = camera.focalLength * scale;
  return scale >= camera.focalScaleRange.x && scale <= camera.focalScaleRange.y &&
    all(focal > vec2f(0.0)) && isFiniteValue(focal.x) && isFiniteValue(focal.y);
}

fn readPoseParameters() -> PoseParameters {
  let threshold = bitcast<f32>(parameters[parametersOffset]);
  let tolerance = bitcast<f32>(parameters[parametersOffset + 1u]);
  let focalLength = vec2f(bitcast<f32>(parameters[parametersOffset + 2u]), bitcast<f32>(parameters[parametersOffset + 3u]));
  let principalPoint = vec2f(bitcast<f32>(parameters[parametersOffset + 4u]), bitcast<f32>(parameters[parametersOffset + 5u]));
  let focalScaleRange = vec2f(bitcast<f32>(parameters[parametersOffset + 6u]), bitcast<f32>(parameters[parametersOffset + 7u]));
  let squared = threshold * threshold;
  let valid = isFiniteValue(threshold) && isFiniteValue(tolerance) && parameters[parametersOffset + 10u] == MODE &&
    threshold >= 0x1p-62 && threshold <= 0x1p63 && squared * f32(ROW_COUNT) <= ${MAXIMUM_ABSOLUTE_POSE_TOTAL_COST} &&
    tolerance >= 0x1p-126 && tolerance <= 1.0 &&
    (MODE == 3u || (
      focalLength.x >= 0x1p-126 && focalLength.y >= 0x1p-126 &&
      isFiniteValue(focalLength.x) && isFiniteValue(focalLength.y) &&
      isFiniteValue(principalPoint.x) && isFiniteValue(principalPoint.y) &&
      (MODE != 2u || (focalScaleRange.x >= 0x1p-126 && focalScaleRange.x <= focalScaleRange.y &&
       isFiniteValue(focalScaleRange.y)))
    ));
  return PoseParameters(squared, tolerance, focalLength, principalPoint, focalScaleRange,
    parameters[parametersOffset + 8u], parameters[parametersOffset + 9u], valid);
}
`;

export function getPoseCorrespondenceWGSL(targetSize: 2 | 3, masked: boolean): string {
  return /* wgsl */ `
struct PoseCorrespondence {
  sourcePoint: vec3f,
  targetPoint: vec3f,
  eligible: bool,
}

fn readPoseCorrespondence(row: u32) -> PoseCorrespondence {
  let sourceStart = sourcePointsOffset + row * 3u;
  let targetStart = targetPointsOffset + row * ${targetSize}u;
  let sourcePoint = vec3f(sourcePoints[sourceStart], sourcePoints[sourceStart + 1u], sourcePoints[sourceStart + 2u]);
  let targetPoint = vec3f(targetPoints[targetStart], targetPoints[targetStart + 1u],
    ${targetSize === 3 ? 'targetPoints[targetStart + 2u]' : '0.0'});
  let eligible = finitePosePoint(sourcePoint) && finitePosePoint(targetPoint) ${masked ? '&& mask[maskOffset + row] != 0u' : ''};
  return PoseCorrespondence(sourcePoint, targetPoint, eligible);
}

fn isPoseInlier(error: f32, thresholdSquared: f32) -> bool {
  return isFiniteValue(error) && error < thresholdSquared;
}

struct PosePixelResidual {
  difference: vec2f,
  projectable: bool,
}

fn getPosePixelResidual(camera: PoseParameters, pose: PoseModel, point: vec3f, targetPoint: vec2f) -> PosePixelResidual {
  if (!finitePosePoint(point) || !(point.z > 0.0)) { return PosePixelResidual(); }
  let projection = (point.xy / point.z) * (camera.focalLength * pose.focalScale);
  let difference = projection - (targetPoint - camera.principalPoint);
  return PosePixelResidual(difference, isFiniteValue(difference.x) && isFiniteValue(difference.y));
}

fn getPoseSquaredError(camera: PoseParameters, pose: PoseModel, correspondenceRow: PoseCorrespondence) -> f32 {
  let point = pose.rotation * correspondenceRow.sourcePoint + pose.translation;
  if (MODE == 3u) {
    let residual = point - correspondenceRow.targetPoint;
    return dot(residual, residual);
  }
  let residual = getPosePixelResidual(camera, pose, point, correspondenceRow.targetPoint.xy);
  if (!residual.projectable) { return getNaN(); }
  return dot(residual.difference, residual.difference);
}
`;
}

export function getPoseStorageWGSL(name: string, writable = false): string {
  const suffix = name[0].toUpperCase() + name.slice(1);
  return /* wgsl */ `
fn read${suffix}(modelIndex: u32) -> PoseModel {
  let start = ${name}Offset + modelIndex * ${POSE_MODEL_WORDS}u;
  let rotation = mat3x3f(
    vec3f(${name}[start], ${name}[start + 4u], ${name}[start + 8u]),
    vec3f(${name}[start + 1u], ${name}[start + 5u], ${name}[start + 9u]),
    vec3f(${name}[start + 2u], ${name}[start + 6u], ${name}[start + 10u])
  );
  return PoseModel(rotation, vec3f(${name}[start + 3u], ${name}[start + 7u], ${name}[start + 11u]), ${name}[start + 12u]);
}
${
  writable
    ? /* wgsl */ `
fn write${suffix}(modelIndex: u32, model: PoseModel) {
  let start = ${name}Offset + modelIndex * ${POSE_MODEL_WORDS}u;
  for (var component = 0u; component < 12u; component++) {
    let row = component / 4u;
    let column = component % 4u;
    var value = model.translation[row];
    if (column < 3u) { value = model.rotation[column][row]; }
    ${name}[start + component] = value;
  }
  ${name}[start + 12u] = model.focalScale;
}
`
    : ''
}
`;
}

export const POSE_SCORE_WGSL = /* wgsl */ `
fn poseCauchyLoss(residual: f32, scale: f32) -> f32 {
  let magnitude = abs(residual);
  // Taking logarithms of magnitudes keeps this finite even when the residual square overflows.
  if (magnitude > scale) {
    let inverseRatio = scale / magnitude;
    return 2.0 * (log(magnitude) - log(scale)) + log(1.0 + inverseRatio * inverseRatio);
  }
  let scaled = magnitude / scale;
  let ratio = scaled * scaled;
  if (ratio < 1e-4) { return ratio * (1.0 - 0.5 * ratio); }
  return log(1.0 + ratio);
}

fn poseTruncatedLoss(residual: vec2f, threshold: f32) -> f32 {
  let scaled = clamp(residual / threshold, vec2f(-1.0), vec2f(1.0));
  return dot(scaled, scaled);
}

fn poseCostBetter(first: vec2u, second: vec2u) -> bool {
  return first.y < second.y || (first.y == second.y && first.x > second.x);
}
`;

export const POSE_SUM_WGSL = /* wgsl */ `
var<workgroup> poseCounts: array<u32, 64>;
var<workgroup> poseCosts: array<vec3f, 64>;
var<workgroup> poseInvalidProjections: array<u32, 64>;

fn sumPoseScore(lane: u32, count: u32, costs: vec3f, invalidProjection: u32) {
  poseCounts[lane] = count;
  poseCosts[lane] = costs;
  poseInvalidProjections[lane] = invalidProjection;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      poseCounts[lane] += poseCounts[lane + stride];
      poseCosts[lane] += poseCosts[lane + stride];
      poseInvalidProjections[lane] |= poseInvalidProjections[lane + stride];
    }
    workgroupBarrier();
  }
}
`;

export const POSE_STATISTIC_SUM_WGSL = /* wgsl */ `
${SEGMENT_PARTIAL_SUMS_WGSL}

fn sumPoseStatistic(localInvocationIndex: u32, partialSum: f32) {
  ${getSegmentTreeSumWGSL()}
}
`;

export const POSE_STATISTIC_MAX_WGSL = /* wgsl */ `
${SEGMENT_PARTIAL_SUMS_WGSL}

fn maxPoseStatistic(localInvocationIndex: u32, partialSum: f32) {
  ${getSegmentTreeSumWGSL('max')}
}
`;
