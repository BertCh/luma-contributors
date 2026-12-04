// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  KEYFRAME_PARAMETER_LIMITS,
  KEYFRAME_POSE_WORD_COUNT,
  MAXIMUM_KEYFRAME_PIXEL_COORDINATE,
  MAXIMUM_KEYFRAME_TRACK_COUNT
} from './keyframe-selection-parameters';

export const KEYFRAME_STATE_WORD_COUNT = 8;
export const KEYFRAME_BEARING_WORD_COUNT = 4;

const STATE = /* wgsl */ `
const REFERENCE_ROW: u32 = 0u;
const REQUIRED_COUNT: u32 = 1u;
const INVALID_COUNT: u32 = 2u;
const ITERATION_COUNT: u32 = 3u;
const INPUT_COMPLETE: u32 = 4u;
const MATCH_COUNT: u32 = 5u;
const PARAMETERS_VALID: u32 = 6u;
const APPROXIMATION: u32 = 7u;
const MISSING_ROW: u32 = 0xffffffffu;
`;

const PARAMETERS = /* wgsl */ `
const FOCAL_LENGTH_X: u32 = 0u;
const FOCAL_LENGTH_Y: u32 = 1u;
const PRINCIPAL_POINT_X: u32 = 2u;
const PRINCIPAL_POINT_Y: u32 = 3u;
const MINIMUM_OVERLAP: u32 = 4u;
const MINIMUM_PARALLAX: u32 = 5u;
const MINIMUM_TRACK_SURVIVAL: u32 = 6u;
`;

const POSE_WORDS = /* wgsl */ `
const POSE_WORD_COUNT: u32 = ${KEYFRAME_POSE_WORD_COUNT}u;
`;

const READ_POSE = /* wgsl */ `
${POSE_WORDS}
override CAMERA_TO_WORLD: u32;
fn readPoseWord(frameRow: u32, word: u32) -> f32 {
  return bitcast<f32>(poses[posesOffset + frameRow * POSE_WORD_COUNT + word]);
}
fn readRotationRow(frameRow: u32, row: u32) -> vec3<f32> {
  let firstWord = row * 4u;
  return vec3<f32>(readPoseWord(frameRow, firstWord),
                   readPoseWord(frameRow, firstWord + 1u),
                   readPoseWord(frameRow, firstWord + 2u));
}
fn readTranslation(frameRow: u32) -> vec3<f32> {
  return vec3<f32>(readPoseWord(frameRow, 3u),
                   readPoseWord(frameRow, 7u),
                   readPoseWord(frameRow, 11u));
}
fn readCameraToWorld(frameRow: u32) -> mat3x3f {
  let first = readRotationRow(frameRow, 0u);
  let second = readRotationRow(frameRow, 1u);
  let third = readRotationRow(frameRow, 2u);
  if (CAMERA_TO_WORLD != 0u) { return transpose(mat3x3f(first, second, third)); }
  let firstColumn = cross(second, third);
  return mat3x3f(firstColumn, cross(third, first), cross(first, second)) *
    (1.0 / dot(first, firstColumn));
}
fn readCameraCenter(frameRow: u32) -> vec3f {
  let translation = readTranslation(frameRow);
  if (CAMERA_TO_WORLD != 0u) { return translation; }
  return -(readCameraToWorld(frameRow) * translation);
}
`;

const BEARING_WORDS = /* wgsl */ `
const BEARING_WORD_COUNT: u32 = ${KEYFRAME_BEARING_WORD_COUNT}u;
`;

const COUNTS = /* wgsl */ `
// A sum of at most 256 observations cannot carry into the next nine-bit field.
const CURRENT_COUNT_SHIFT: u32 = 9u;
const SHARED_COUNT_SHIFT: u32 = 18u;
const COUNT_MASK: u32 = 511u;
// 256 * pi * 2^20 fits in uint32. Integer reduction is independent of lane order.
const PARALLAX_SCALE: f32 = 1048576.0;
`;

export const INITIALIZE_KEYFRAMES_DECLARATIONS = /* wgsl */ `
${STATE}
${PARAMETERS}
${IS_FINITE_VALUE_WGSL}
fn parameterInRange(word: u32, minimum: f32, maximum: f32) -> bool {
  let value = bitcast<f32>(parameterWords[parameterWordsOffset + word]);
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn unitIntervalParameter(word: u32) -> bool {
  let bits = parameterWords[parameterWordsOffset + word];
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`;

export function getInitializeKeyframesBody(
  hasObservationComplete: boolean,
  hasMatchCount: boolean,
  hasMatchComplete: boolean,
  hasMatchOverflow: boolean,
  matchCapacity: number
): string {
  const {MINIMUM_FOCAL_LENGTH, MAXIMUM_FOCAL_LENGTH, MAXIMUM_PARALLAX} = KEYFRAME_PARAMETER_LIMITS;
  const minimumFocalLength = getWGSLFloatLiteral(MINIMUM_FOCAL_LENGTH);
  const maximumFocalLength = getWGSLFloatLiteral(MAXIMUM_FOCAL_LENGTH);
  const maximumPixel = getWGSLFloatLiteral(MAXIMUM_KEYFRAME_PIXEL_COORDINATE);
  const maximumParallax = getWGSLFloatLiteral(MAXIMUM_PARALLAX);
  const matchCount = hasMatchCount
    ? 'sourceMatchCount[sourceMatchCountOffset]'
    : `${matchCapacity}u`;
  const certificates = [
    hasObservationComplete ? 'observationComplete[observationCompleteOffset] == 1u' : 'false',
    hasMatchComplete ? 'matchComplete[matchCompleteOffset] == 1u' : String(matchCapacity === 0),
    hasMatchOverflow ? 'matchOverflow[matchOverflowOffset] == 0u' : 'true'
  ].join(' && ');
  return /* wgsl */ `
let suppliedMatchCount = ${matchCount};
let inputComplete = ${certificates} && suppliedMatchCount <= ${matchCapacity}u;
let parametersValid =
  parameterInRange(FOCAL_LENGTH_X, ${minimumFocalLength}, ${maximumFocalLength}) &&
  parameterInRange(FOCAL_LENGTH_Y, ${minimumFocalLength}, ${maximumFocalLength}) &&
  parameterInRange(PRINCIPAL_POINT_X, -${maximumPixel}, ${maximumPixel}) &&
  parameterInRange(PRINCIPAL_POINT_Y, -${maximumPixel}, ${maximumPixel}) &&
  unitIntervalParameter(MINIMUM_OVERLAP) &&
  parameterInRange(MINIMUM_PARALLAX, 0.0, ${maximumParallax}) &&
  unitIntervalParameter(MINIMUM_TRACK_SURVIVAL);
state[stateOffset + REFERENCE_ROW] = MISSING_ROW;
state[stateOffset + REQUIRED_COUNT] = 0u;
state[stateOffset + INVALID_COUNT] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + INPUT_COMPLETE] = u32(inputComplete);
state[stateOffset + MATCH_COUNT] = min(suppliedMatchCount, ${matchCapacity}u);
state[stateOffset + PARAMETERS_VALID] = u32(parametersValid);
state[stateOffset + APPROXIMATION] = 0u;
`;
}

export const VALIDATE_KEYFRAME_POSES_DECLARATIONS = /* wgsl */ `
${STATE}
${READ_POSE}
${IS_FINITE_VALUE_WGSL}
fn isFiniteVector(position: vec3<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}
fn isRigidPose(frameRow: u32) -> bool {
  let first = readRotationRow(frameRow, 0u);
  let second = readRotationRow(frameRow, 1u);
  let third = readRotationRow(frameRow, 2u);
  if (!(isFiniteVector(first) && isFiniteVector(second) && isFiniteVector(third) &&
        isFiniteVector(readTranslation(frameRow)))) {
    return false;
  }
  if (any(abs(first) > vec3<f32>(2.0)) || any(abs(second) > vec3<f32>(2.0)) ||
      any(abs(third) > vec3<f32>(2.0))) {
    return false;
  }
  const tolerance: f32 = 0.001;
  return abs(dot(first, first) - 1.0) <= tolerance &&
         abs(dot(second, second) - 1.0) <= tolerance &&
         abs(dot(third, third) - 1.0) <= tolerance &&
         abs(dot(first, second)) <= tolerance && abs(dot(first, third)) <= tolerance &&
         abs(dot(second, third)) <= tolerance &&
         abs(dot(cross(first, second), third) - 1.0) <= tolerance &&
         isFiniteVector(readCameraCenter(frameRow));
}
`;

export const VALIDATE_KEYFRAME_POSES_BODY = /* wgsl */ `
frameRanks[frameRanksOffset + index] = MISSING_ROW;
poseValidity[poseValidityOffset + index] = u32(isRigidPose(index));
`;

export const PREPARE_KEYFRAME_BEARINGS_DECLARATIONS = /* wgsl */ `
${STATE}
${PARAMETERS}
${READ_POSE}
${BEARING_WORDS}
${IS_FINITE_VALUE_WGSL}
override FRAME_COUNT: u32;
override BUDGET: u32;
const MAXIMUM_PIXEL: f32 = ${getWGSLFloatLiteral(MAXIMUM_KEYFRAME_PIXEL_COORDINATE)};
`;

export const PREPARE_KEYFRAME_BEARINGS_BODY = /* wgsl */ `
let frameRow = index % BUDGET;
let trackRow = index / BUDGET;
let observation = trackRow * FRAME_COUNT + frameRow;
let bearingBase = bearingsOffset + index * BEARING_WORD_COUNT;
bearings[bearingBase + 3u] = 0.0;
if (state[stateOffset + PARAMETERS_VALID] == 0u || poseValidity[poseValidityOffset + frameRow] == 0u ||
    mask[maskOffset + observation] == 0u) {
  return;
}
let positionOffset = positionsOffset + 2u * observation;
let column = positions[positionOffset];
let row = positions[positionOffset + 1u];
if (!isFiniteValue(column) || !isFiniteValue(row) ||
    abs(column) > MAXIMUM_PIXEL || abs(row) > MAXIMUM_PIXEL) {
  return;
}
let horizontal = (column - parameters[parametersOffset + PRINCIPAL_POINT_X]) /
                 parameters[parametersOffset + FOCAL_LENGTH_X];
let vertical = (row - parameters[parametersOffset + PRINCIPAL_POINT_Y]) /
               parameters[parametersOffset + FOCAL_LENGTH_Y];
// The scale cancels during normalization and avoids an overflowing squared length.
let cameraRay = vec3<f32>(horizontal, vertical, 1.0) / max(1.0, max(abs(horizontal), abs(vertical)));
let worldRay = normalize(readCameraToWorld(frameRow) * cameraRay);
bearings[bearingBase] = worldRay.x;
bearings[bearingBase + 1u] = worldRay.y;
bearings[bearingBase + 2u] = worldRay.z;
bearings[bearingBase + 3u] = 1.0;
`;

export const COMPARE_KEYFRAME_TRACKS_DECLARATIONS = /* wgsl */ `
${STATE}
${READ_POSE}
${COUNTS}
${BEARING_WORDS}
${GUARDED_ATAN2_WGSL}
override BUDGET: u32;
override FRAME_ROW: u32;
fn readBearing(firstWord: u32) -> vec3<f32> {
  return vec3<f32>(bearings[firstWord], bearings[firstWord + 1u], bearings[firstWord + 2u]);
}
`;

export const COMPARE_KEYFRAME_TRACKS_BODY = /* wgsl */ `
let referenceRow = state[stateOffset + REFERENCE_ROW];
let trackBase = bearingsOffset + index * BUDGET * BEARING_WORD_COUNT;
let currentBase = trackBase + FRAME_ROW * BEARING_WORD_COUNT;
let currentUsable = bearings[currentBase + 3u] != 0.0;
var referenceUsable = false;
var angle = 0u;
if (referenceRow != MISSING_ROW) {
  let referenceBase = trackBase + referenceRow * BEARING_WORD_COUNT;
  referenceUsable = bearings[referenceBase + 3u] != 0.0;
  if (currentUsable && referenceUsable &&
      any(readCameraCenter(FRAME_ROW) != readCameraCenter(referenceRow))) {
    let first = readBearing(referenceBase);
    let second = readBearing(currentBase);
    if (any(first != second)) {
      let radians = guardedAtan2(length(cross(first, second)), clamp(dot(first, second), -1.0, 1.0));
      angle = u32(round(radians * PARALLAX_SCALE));
    }
  }
}
trackCounts[trackCountsOffset + index] = u32(referenceUsable) |
  (u32(currentUsable) << CURRENT_COUNT_SHIFT) |
  (u32(currentUsable && referenceUsable) << SHARED_COUNT_SHIFT);
trackAngles[trackAnglesOffset + index] = angle;
`;

export const SELECT_KEYFRAME_DECLARATIONS = /* wgsl */ `
${STATE}
${PARAMETERS}
${COUNTS}
${READ_POSE}
override FRAME_ROW: u32;
// Compare the ratio to the exact binary value recorded in the parameter buffer.
fn isTrackRatioBelow(numerator: u32, denominator: u32, thresholdBits: u32) -> bool {
  let magnitude = thresholdBits & 0x7fffffffu;
  if (numerator == 0u) {
    return magnitude != 0u;
  }
  let exponent = magnitude >> 23u;
  // Both sets use the same track slots, so the union cannot exceed 256.
  // Smaller thresholds cannot exceed the least positive ratio 1/256.
  const minimumExponent: u32 = ${127 - Math.log2(MAXIMUM_KEYFRAME_TRACK_COUNT)}u;
  if (exponent < minimumExponent) {
    return false;
  }
  let shift = 150u - exponent;
  let significand = 0x800000u | (magnitude & 0x7fffffu);
  // A 24-bit significand times at most 256 fits in u32. If the scaled numerator
  // would exceed u32 it cannot be below that product.
  return numerator <= (0xffffffffu >> shift) && (numerator << shift) < denominator * significand;
}
`;

export const SELECT_KEYFRAME_BODY = /* wgsl */ `
if (state[stateOffset + PARAMETERS_VALID] == 0u) {
  return;
}
state[stateOffset + ITERATION_COUNT] += 1u;
let countBits = summedCounts[summedCountsOffset];
let currentCount = (countBits >> CURRENT_COUNT_SHIFT) & COUNT_MASK;
if (currentCount == 0u) {
  state[stateOffset + INVALID_COUNT] += 1u;
  return;
}
let referenceRow = state[stateOffset + REFERENCE_ROW];
if (referenceRow != MISSING_ROW) {
  let referenceCount = countBits & COUNT_MASK;
  let sharedCount = countBits >> SHARED_COUNT_SHIFT;
  let unionCount = referenceCount + currentCount - sharedCount;
  let parallax = f32(summedAngles[summedAnglesOffset]) /
                 (PARALLAX_SCALE * f32(max(1u, sharedCount)));
  if (sharedCount > 0u && any(readCameraCenter(FRAME_ROW) != readCameraCenter(referenceRow))) {
    state[stateOffset + APPROXIMATION] = 1u;
  }
  let parallaxThreshold = bitcast<f32>(parameterWords[parameterWordsOffset + MINIMUM_PARALLAX]);
  let moved = parallax > 0.0 && parallax >= parallaxThreshold;
  let lostOverlap = isTrackRatioBelow(
    sharedCount, unionCount, parameterWords[parameterWordsOffset + MINIMUM_OVERLAP]);
  let lostTracks = isTrackRatioBelow(
    sharedCount, referenceCount, parameterWords[parameterWordsOffset + MINIMUM_TRACK_SURVIVAL]);
  if (!(moved || lostOverlap || lostTracks)) {
    return;
  }
}
frameRanks[frameRanksOffset + FRAME_ROW] = state[stateOffset + REQUIRED_COUNT];
state[stateOffset + REFERENCE_ROW] = FRAME_ROW;
state[stateOffset + REQUIRED_COUNT] += 1u;
`;

export const PUBLISH_KEYFRAMES_DECLARATIONS = /* wgsl */ `
${POSE_WORDS}
override CAPACITY: u32;
`;

export const PUBLISH_KEYFRAMES_BODY = /* wgsl */ `
let frameRow = index / POSE_WORD_COUNT;
let poseWord = index % POSE_WORD_COUNT;
let rank = frameRanks[frameRanksOffset + frameRow];
if (rank < CAPACITY) {
  retainedPoses[retainedPosesOffset + rank * POSE_WORD_COUNT + poseWord] = poses[posesOffset + index];
  if (poseWord == 0u) {
    retainedIds[retainedIdsOffset + rank] = frameRow;
  }
}
`;

export const PUBLISH_KEYFRAME_MATCHES_DECLARATIONS = /* wgsl */ `
${STATE}
override FRAME_COUNT: u32;
override CAPACITY: u32;
`;

export const PUBLISH_KEYFRAME_MATCHES_BODY = /* wgsl */ `
var retained = false;
if (index < state[stateOffset + MATCH_COUNT]) {
  let frameRow = matchFrameRows[matchFrameRowsOffset + index];
  if (frameRow < FRAME_COUNT) {
    retained = frameRanks[frameRanksOffset + frameRow] < CAPACITY;
  }
}
matchValidity[matchValidityOffset + index] = u32(retained);
`;

export const PUBLISH_KEYFRAME_COUNT_DECLARATIONS = /* wgsl */ `
${STATE}
override CAPACITY: u32;
`;

export const PUBLISH_KEYFRAME_COUNT_BODY = /* wgsl */ `
let selectedCount = state[stateOffset + REQUIRED_COUNT];
count[countOffset] = min(selectedCount, CAPACITY);
requiredCount[requiredCountOffset] = selectedCount;
overflow[overflowOffset] = u32(selectedCount > CAPACITY);
invalidCount[invalidCountOffset] = state[stateOffset + INVALID_COUNT];
`;

export const PUBLISH_KEYFRAME_COMPLETENESS_DECLARATIONS = /* wgsl */ `
${STATE}
override FRAME_COUNT: u32;
override BUDGET: u32;
override CAPACITY: u32;
`;

export const PUBLISH_KEYFRAME_COMPLETENESS_BODY = /* wgsl */ `
let executed = state[stateOffset + ITERATION_COUNT];
let usableParameters = state[stateOffset + PARAMETERS_VALID] != 0u;
let exhausted = usableParameters && BUDGET < FRAME_COUNT;
let certified = usableParameters && !exhausted && state[stateOffset + INPUT_COMPLETE] == 1u &&
  state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + REQUIRED_COUNT] <= CAPACITY;
iterationCount[iterationCountOffset] = executed;
iterationLimitReached[iterationLimitReachedOffset] = u32(exhausted);
complete[completeOffset] = u32(certified);
approximation[approximationOffset] = state[stateOffset + APPROXIMATION];
`;
