// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_LESS_SHADER_MODULE} from '../../analysis-core/kernels/uint64-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_QUIET_NAN_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {FLOAT32_SCALE_DOWN_WGSL} from '../../dataframe-analysis/column-classification/float32-scale-down-wgsl';
import {TIME_WORDS_WGSL} from '../../dataframe-analysis/time-window-filter/time-words';
import type {ObjectTracks3DPlan} from './gpu-object-tracks-3d';
import {
  MAXIMUM_OBJECT_TRACKS_3D_PRINCIPAL_MAGNITUDE,
  MINIMUM_OBJECT_TRACKS_3D_FOCAL_LENGTH,
  OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT,
  OBJECT_TRACKS_3D_INVALID_IDS,
  OBJECT_TRACKS_3D_INVALID_STAMPS
} from './object-tracks-3d-parameters';

const STAMP = GPU_FRAME_STAMP_LAYOUT;
const MOTION_WORD_COUNT = OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT;

const FINITE_POSITION_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isFinitePosition(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;

export const OBJECT_TRACKS_STAMP_VALIDATION_WGSL = /* wgsl */ `
${TIME_WORDS_WGSL}
${UINT64_LESS_SHADER_MODULE.source}
fn inputFrameStamp(frame: u32) -> vec4u {
  let start = frameStampsOffset + frame * ${STAMP.wordCount}u;
  return vec4u(
    frameStamps[start + ${STAMP.frameIndexLow}u],
    frameStamps[start + ${STAMP.frameIndexHigh}u],
    frameStamps[start + ${STAMP.timestampMicrosecondsLow}u],
    frameStamps[start + ${STAMP.timestampMicrosecondsHigh}u]
  );
}
`;

export const OBJECT_TRACKS_POSE_TRANSLATION_WGSL = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('poses', 'pose')}
fn readCameraToWorld(frame: u32) -> array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}> {
  return load_poses(posesOffset + frame * ${GPU_POSE_RECORD_LAYOUT.wordCount}u);
}
`;

export const OBJECT_TRACKS_POSE_VALIDATION_WGSL = /* wgsl */ `
${FINITE_POSITION_WGSL}
${VALID_MATRIX_POSE_BASIS_WGSL}
fn validPose(pose: array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}>) -> bool {
  let rotation = poseRecordRotation(pose);
  if (!isFinitePosition(poseRecordTranslation(pose)) ||
      !isFinitePosition(rotation[0]) || !isFinitePosition(rotation[1]) ||
      !isFinitePosition(rotation[2])) { return false; }
  return poseConvertIsRigid(rotation);
}
`;

const FRAME_MOTION_WGSL = /* wgsl */ `
fn readFrameTranslation(frame: u32) -> vec3f {
  let start = frameMotionOffset + frame * ${MOTION_WORD_COUNT}u + ${STAMP.wordCount}u;
  return bitcast<vec3f>(vec3u(frameMotion[start], frameMotion[start + 1u], frameMotion[start + 2u]));
}

fn readFrameTime(frame: u32) -> vec2u {
  let start = frameMotionOffset + frame * ${MOTION_WORD_COUNT}u;
  return vec2u(
    frameMotion[start + ${STAMP.timestampMicrosecondsLow}u],
    frameMotion[start + ${STAMP.timestampMicrosecondsHigh}u]
  );
}
`;

export function getValidateMetadataBody(plan: ObjectTracks3DPlan): string {
  const {frameCount, objectCount, cameraToWorld} = plan;
  return /* wgsl */ `
  if (index < ${objectCount}u) {
    let objectId = objectIds[objectIdsOffset + index];
    var invalidId = objectId == ${GPU_BACKGROUND_LABEL}u;
    if (index > 0u) {
      invalidId = invalidId || objectId <= objectIds[objectIdsOffset + index - 1u];
    }
    if (invalidId) {
      atomicOr(&metadata[metadataOffset], ${OBJECT_TRACKS_3D_INVALID_IDS}u);
    }
  }
  if (index < ${frameCount}u) {
    let stamp = inputFrameStamp(index);
    ${
      cameraToWorld
        ? /* wgsl */ `
    let pose = readCameraToWorld(index);
    let translation = poseRecordTranslation(pose);
    let poseValid = validPose(pose);
    `
        : 'let translation = vec3f(0.0); let poseValid = true;'
    }
    let start = frameMotionOffset + index * ${MOTION_WORD_COUNT}u;
    frameMotion[start + ${STAMP.frameIndexLow}u] = stamp.x;
    frameMotion[start + ${STAMP.frameIndexHigh}u] = stamp.y;
    frameMotion[start + ${STAMP.timestampMicrosecondsLow}u] = stamp.z;
    frameMotion[start + ${STAMP.timestampMicrosecondsHigh}u] = stamp.w;
    frameMotion[start + ${STAMP.wordCount}u] = bitcast<u32>(translation.x);
    frameMotion[start + ${STAMP.wordCount + 1}u] = bitcast<u32>(translation.y);
    frameMotion[start + ${STAMP.wordCount + 2}u] = bitcast<u32>(translation.z);
    frameMotion[start + ${STAMP.wordCount + 3}u] = u32(poseValid);
    if (index > 0u) {
      let previous = inputFrameStamp(index - 1u);
      if (!isLessUint64(previous.yx, stamp.yx) || timeWordsCompare(previous.zw, stamp.zw) >= 0i) {
        atomicOr(&metadata[metadataOffset], ${OBJECT_TRACKS_3D_INVALID_STAMPS}u);
      }
    }
  }`;
}

export function getObjectSlotDeclaration(objectCount: number): string {
  return /* wgsl */ `
${getBinarySearchWGSL('objectIds')}
fn findObjectSlot(objectId: u32) -> u32 {
  let slot = lowerBoundObjectIds(0u, ${objectCount}u, objectId);
  if (slot < ${objectCount}u && objectIds[objectIdsOffset + slot] == objectId) {
    return slot;
  }
  return ${objectCount}u;
}
`;
}

export function getMaskLocationsBody(plan: ObjectTracks3DPlan): string {
  const {frameCount, objectCount, rowCount, pixelsPerFrame, labelSlotCount, labelEncoding} = plan;
  return /* wgsl */ `
  let destination = locationsOffset + index * 2u;
  locations[destination] = ${rowCount}u;
  locations[destination + 1u] = 0u;
  if ((metadata[metadataOffset] & ${OBJECT_TRACKS_3D_INVALID_IDS}u) != 0u) { return; }
  let label = labels[labelsOffset + index];
  if (label == ${GPU_BACKGROUND_LABEL}u) { return; }
  let frame = index / ${pixelsPerFrame}u;
  ${
    labelSlotCount > 0
      ? /* wgsl */ `
  if (label >= ${labelSlotCount}u) { return; }
  let objectId = labelSlotObjectIds[labelSlotObjectIdsOffset + frame * ${labelSlotCount}u + label];
  let slot = findObjectSlot(objectId);
  `
      : labelEncoding === 'object-id'
        ? 'let slot = findObjectSlot(label);'
        : 'let slot = label;'
  }
  if (slot >= ${objectCount}u) { return; }
  locations[destination] = slot * ${frameCount}u + frame;
  locations[destination + 1u] = index;
`;
}

export function getTrackLocationsBody(plan: ObjectTracks3DPlan): string {
  const {frameCount, objectCount, rowCount, width, height, pixelsPerFrame, maskSampleCount} = plan;
  return /* wgsl */ `
  let destination = locationsOffset + (index + ${maskSampleCount}u) * 2u;
  locations[destination] = ${rowCount}u;
  locations[destination + 1u] = 0u;
  if ((metadata[metadataOffset] & ${OBJECT_TRACKS_3D_INVALID_IDS}u) != 0u ||
      trackingValidity[trackingValidityOffset + index] == 0u) { return; }
  let logit = occlusionLogits[occlusionLogitsOffset + index];
  if (!isFiniteValue(logit)) { return; }
  let query = index / ${frameCount}u;
  let frame = index % ${frameCount}u;
  let slot = findObjectSlot(queryObjectIds[queryObjectIdsOffset + query]);
  if (slot == ${objectCount}u) { return; }
  let trajectoryRow = slot * ${frameCount}u + frame;
  if (logit > 0.0) {
    atomicOr(&visibilityEvidence[visibilityEvidenceOffset + trajectoryRow], 1u);
    return;
  }
  let pixelX = queryPositions[queryPositionsOffset + index * 2u];
  let pixelY = queryPositions[queryPositionsOffset + index * 2u + 1u];
  if (!isFiniteValue(pixelX) || !isFiniteValue(pixelY) ||
      pixelX < pixelEdgeToCentre(0.0) || pixelX >= pixelEdgeToCentre(${width}.0) ||
      pixelY < pixelEdgeToCentre(0.0) || pixelY >= pixelEdgeToCentre(${height}.0)) { return; }
  // A float just below a half-integer can round up if 0.5 is added before floor.
  let pixel = vec2f(pixelX, pixelY);
  let lower = floor(pixel);
  let cell = vec2u(lower + select(vec2f(0.0), vec2f(1.0), pixel - lower >= vec2f(0.5)));
  atomicOr(&visibilityEvidence[visibilityEvidenceOffset + trajectoryRow], 2u);
  locations[destination] = trajectoryRow;
  locations[destination + 1u] = frame * ${pixelsPerFrame}u + cell.y * ${width}u + cell.x;
`;
}

export function getLiftDeclarations(hasDepth: boolean): string {
  return hasDepth
    ? FINITE_POSITION_WGSL +
        GPU_CAMERA_GEOMETRY_WGSL +
        getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole')
    : FINITE_POSITION_WGSL;
}

export function getLiftBody(plan: ObjectTracks3DPlan): string {
  const {geometry, pointTracks, rowCount, pixelsPerFrame, width, maskSampleCount} = plan;
  return /* wgsl */ `
  groupKeys[groupKeysOffset + index] = ${rowCount}u;
  let source = locationsOffset + index * 2u;
  let trajectoryRow = locations[source];
  if (trajectoryRow == ${rowCount}u) { return; }
  let pixel = locations[source + 1u];
  ${geometry.validity ? 'if (geometryValidity[geometryValidityOffset + pixel] == 0u) { return; }' : ''}
  ${
    geometry.kind === 'point-map'
      ? /* wgsl */ `
  let component = pointMapOffset + 3u * pixel;
  let position = vec3f(pointMap[component], pointMap[component + 1u], pointMap[component + 2u]);
  `
      : /* wgsl */ `
  let pixelDepth = depth[depthOffset + pixel];
  if (!(pixelDepth > 0.0) || !isFiniteValue(pixelDepth)) { return; }
  let frame = pixel / ${pixelsPerFrame}u;
  let pixelInFrame = pixel % ${pixelsPerFrame}u;
  let camera = load_intrinsics(intrinsicsOffset + ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u * frame);
  let focal = vec2f(camera[${GPU_PINHOLE_RECORD_LAYOUT.fx}u], camera[${GPU_PINHOLE_RECORD_LAYOUT.fy}u]);
  let principal = vec2f(camera[${GPU_PINHOLE_RECORD_LAYOUT.cx}u], camera[${GPU_PINHOLE_RECORD_LAYOUT.cy}u]);
  let minimumFocal = vec2f(${MINIMUM_OBJECT_TRACKS_3D_FOCAL_LENGTH});
  let maximumPrincipal = vec2f(${MAXIMUM_OBJECT_TRACKS_3D_PRINCIPAL_MAGNITUDE}.0);
  if (!all(focal >= minimumFocal) || !all(abs(principal) <= maximumPrincipal) ||
      !isFiniteValue(focal.x) || !isFiniteValue(focal.y) ||
      !isFiniteValue(principal.x) || !isFiniteValue(principal.y)) { return; }
  var pixelPosition = vec2f(f32(pixelInFrame % ${width}u), f32(pixelInFrame / ${width}u));
  ${
    pointTracks
      ? /* wgsl */ `
  if (index >= ${maskSampleCount}u) {
    let queryComponent = queryPositionsOffset + (index - ${maskSampleCount}u) * 2u;
    pixelPosition = vec2f(queryPositions[queryComponent], queryPositions[queryComponent + 1u]);
  }
  `
      : ''
  }
  let position = unprojectPinhole(pixelPosition, pixelDepth, camera);
  `
  }
  if (!isFinitePosition(position) || !(position.z > 0.0)) { return; }
  let destination = liftedOffset + index * 3u;
  lifted[destination] = position.x;
  lifted[destination + 1u] = position.y;
  lifted[destination + 2u] = position.z;
  groupKeys[groupKeysOffset + index] = trajectoryRow;
`;
}

export const OBJECT_TRACKS_TRANSFORM_WGSL = /* wgsl */ `
${FINITE_POSITION_WGSL}
${OBJECT_TRACKS_POSE_TRANSLATION_WGSL}
`;

export function getTransformBody(plan: ObjectTracks3DPlan): string {
  return /* wgsl */ `
  let trajectoryRow = groupKeys[groupKeysOffset + index];
  if (trajectoryRow == ${plan.rowCount}u) { return; }
  let frame = trajectoryRow % ${plan.frameCount}u;
  if (frameMotion[frameMotionOffset + frame * ${MOTION_WORD_COUNT}u + ${STAMP.wordCount + 3}u] == 0u) {
    groupKeys[groupKeysOffset + index] = ${plan.rowCount}u;
    return;
  }
  ${
    plan.cameraToWorld?.validity
      ? /* wgsl */ `
  if (poseValidity[poseValidityOffset + frame] == 0u) {
    groupKeys[groupKeysOffset + index] = ${plan.rowCount}u;
    return;
  }
  `
      : ''
  }
  let component = liftedOffset + index * 3u;
  let position = vec3f(lifted[component], lifted[component + 1u], lifted[component + 2u]);
  let pose = readCameraToWorld(frame);
  let rotated = poseRecordRotation(pose) * position;
  // Check the world range without rounding the rotated points stored for the order statistics.
  if (!isFinitePosition(rotated + poseRecordTranslation(pose))) {
    groupKeys[groupKeysOffset + index] = ${plan.rowCount}u;
    return;
  }
  // The translation is common to this frame's samples. Keep it out of the stored order statistics.
  lifted[component] = rotated.x;
  lifted[component + 1u] = rotated.y;
  lifted[component + 2u] = rotated.z;
`;
}

export const OBJECT_TRACKS_COORDINATE_KEY_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
`;

export function getCoordinateKeyBody(axis: number, rowCount: number): string {
  return /* wgsl */ `
  coordinateKeys[coordinateKeysOffset + index] = 0u;
  if (groupKeys[groupKeysOffset + index] == ${rowCount}u) { return; }
  let coordinate = lifted[liftedOffset + index * 3u + ${axis}u];
  coordinateKeys[coordinateKeysOffset + index] = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(coordinate));
`;
}

export const OBJECT_TRACKS_MEDIAN_WGSL = /* wgsl */ `
${DECODE_ORDERED_KEY_WGSL}
${GET_QUIET_NAN_WGSL}
${FLOAT32_SCALE_DOWN_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
fn middleValue(lower: f32, upper: f32) -> f32 {
  // Sum first for one rounding at ordinary magnitudes. Use exponent scaling in the large
  // same-sign case so reassociation cannot form the unscaled sum.
  if ((lower < 0.0) == (upper < 0.0) && max(abs(lower), abs(upper)) > 1.7014117e38) {
    return scaleDownFloat32(lower, 1u) + scaleDownFloat32(upper, 1u);
  }
  return (lower + upper) * 0.5;
}
`;

export function getMedianBody(axis: number, hasPoses: boolean): string {
  return /* wgsl */ `
  let first = segmentOffsets[segmentOffsetsOffset + index];
  let end = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let count = end - first;
  let destination = mediansOffset + index * ${hasPoses ? 6 : 3}u + ${axis}u;
  medians[destination] = getQuietNaN();
  ${hasPoses ? 'medians[destination + 3u] = 0.0;' : ''}
  if (count > 0u) {
    let lower = decodeOrderedKey(sortedCoordinates[sortedCoordinatesOffset + first + (count - 1u) / 2u]);
    let upper = decodeOrderedKey(sortedCoordinates[sortedCoordinatesOffset + first + count / 2u]);
    let midpoint = middleValue(lower, upper);
    medians[destination] = midpoint;
    ${
      hasPoses
        ? /* wgsl */ `
    // Keep the discarded low bits until the pose translation and temporal difference.
    if ((lower < 0.0) == (upper < 0.0) && max(abs(lower), abs(upper)) > 1.7014117e38) {
      medians[destination + 3u] = getAdditionRoundingError(
        scaleDownFloat32(lower, 1u), scaleDownFloat32(upper, 1u), midpoint
      );
    } else {
      medians[destination + 3u] = getAdditionRoundingError(lower, upper, midpoint * 2.0) * 0.5;
    }
    `
        : ''
    }
  }
`;
}

export function getPublishObservationBody(hasPointTracks: boolean): string {
  return /* wgsl */ `
  let count = segmentOffsets[segmentOffsetsOffset + index + 1u] - segmentOffsets[segmentOffsetsOffset + index];
  pointCount[pointCountOffset + index] = count;
  validity[validityOffset + index] = select(0u, 1u, count != 0u);
  gaps[gapsOffset + index] = select(0u, 1u, count == 0u);
  let hidden = ${hasPointTracks ? 'visibilityEvidence[visibilityEvidenceOffset + index] == 1u' : 'false'};
  occlusions[occlusionsOffset + index] = select(0u, 1u, count == 0u && hidden);
`;
}

const TRANSLATED_MEDIAN_WGSL = /* wgsl */ `
fn translatedMedian(midpoint: f32, translation: f32, correction: f32) -> f32 {
  let translated = midpoint + translation;
  if (correction == 0.0) { return translated; }
  if (translated == 0.0) { return correction; }
  return translated + (getAdditionRoundingError(midpoint, translation, translated) + correction);
}
`;

export const OBJECT_TRACKS_PUBLISH_CENTROID_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${FRAME_MOTION_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${TRANSLATED_MEDIAN_WGSL}
`;

export function getPublishCentroidBody(frameCount: number, hasPoses: boolean): string {
  return /* wgsl */ `
  let frame = index % ${frameCount}u;
  let slot = index / ${frameCount}u;
  let sourceStamp = frameMotionOffset + frame * ${MOTION_WORD_COUNT}u;
  let destinationStamp = outputFrameStampsOffset + index * ${STAMP.wordCount}u;
  ${Array.from(
    {length: STAMP.wordCount},
    (_, word) =>
      `outputFrameStamps[destinationStamp + ${word}u] = frameMotion[sourceStamp + ${word}u];`
  ).join('\n  ')}
  let idsValid = (metadata[metadataOffset] & ${OBJECT_TRACKS_3D_INVALID_IDS}u) == 0u;
  outputObjectId[outputObjectIdOffset + index] = select(
    ${GPU_BACKGROUND_LABEL}u, objectIds[objectIdsOffset + slot], idsValid
  );
  let component = index * 3u;
  let start = mediansOffset + index * ${hasPoses ? 6 : 3}u;
  var position = vec3f(medians[start], medians[start + 1u], medians[start + 2u]);
  ${
    hasPoses
      ? /* wgsl */ `
  if (isFiniteValue(position.x)) {
    let translation = readFrameTranslation(frame);
    position = vec3f(
      translatedMedian(position.x, translation.x, medians[start + 3u]),
      translatedMedian(position.y, translation.y, medians[start + 4u]),
      translatedMedian(position.z, translation.z, medians[start + 5u])
    );
  }
  `
      : ''
  }
  xyz[xyzOffset + component] = position.x;
  xyz[xyzOffset + component + 1u] = position.y;
  xyz[xyzOffset + component + 2u] = position.z;
`;
}

export const OBJECT_TRACKS_VELOCITY_WGSL = /* wgsl */ `
${FINITE_POSITION_WGSL}
${GET_QUIET_NAN_WGSL}
${FRAME_MOTION_WGSL}
${TIME_WORDS_WGSL}
${FLOAT32_SCALE_DOWN_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${TRANSLATED_MEDIAN_WGSL}
fn differenceMayOverflow(first: f32, second: f32) -> bool {
  return ((first < 0.0) != (second < 0.0)) && max(abs(first), abs(second)) > 1.7014117e38;
}

fn differenceRate(current: f32, previous: f32, elapsed: f32) -> f32 {
  // Scale both the displacement operands and the elapsed time by one half. Exponent
  // scaling prevents reassociation from forming the overflowing unscaled displacement.
  if (differenceMayOverflow(current, previous)) {
    let halfDifference = scaleDownFloat32(current, 1u) - scaleDownFloat32(previous, 1u);
    return halfDifference / (elapsed * 0.5);
  }
  return (current - previous) / elapsed;
}

fn exposesMedianCorrection(midpoint: f32, translation: f32, correction: f32) -> bool {
  if (correction == 0.0) { return false; }
  let translated = midpoint + translation;
  return abs(translated) < abs(midpoint) &&
    translatedMedian(midpoint, translation, correction) != translated;
}

fn worldDifferenceRate(
  current: f32, previous: f32, currentTranslation: f32, previousTranslation: f32,
  currentCorrection: f32, previousCorrection: f32, elapsed: f32
) -> f32 {
  let correction = currentCorrection - previousCorrection;
  if (currentTranslation == previousTranslation) {
    // Keep the committed rounded-median rate unless cancelling the common translation
    // makes a discarded midpoint bit observable in a published world position.
    if (correction == 0.0 ||
        !(exposesMedianCorrection(current, currentTranslation, currentCorrection) ||
          exposesMedianCorrection(previous, previousTranslation, previousCorrection))) {
      return differenceRate(current, previous, elapsed);
    }
    if (current == previous) { return correction / elapsed; }
    if (differenceMayOverflow(current, previous)) {
      let halfDifference = scaleDownFloat32(current, 1u) - scaleDownFloat32(previous, 1u);
      return (halfDifference + correction * 0.5) / (elapsed * 0.5);
    }
    let difference = current - previous;
    let residual = getAdditionRoundingError(current, -previous, difference) + correction;
    return (difference + residual) / elapsed;
  }
  if (differenceMayOverflow(current, previous) ||
      differenceMayOverflow(currentTranslation, previousTranslation)) {
    let rotatedHalf = scaleDownFloat32(current, 1u) - scaleDownFloat32(previous, 1u);
    let translationHalf = scaleDownFloat32(currentTranslation, 1u) - scaleDownFloat32(previousTranslation, 1u);
    if (correction == 0.0) {
      return differenceRate(rotatedHalf, -translationHalf, elapsed * 0.5);
    }
    return ((rotatedHalf + translationHalf) + correction * 0.5) / (elapsed * 0.5);
  }
  let rotatedDifference = current - previous;
  let translationDifference = currentTranslation - previousTranslation;
  // Opposing motion can cancel the rounded differences and expose their discarded bits.
  if ((rotatedDifference < 0.0 && translationDifference > 0.0) ||
      (rotatedDifference > 0.0 && translationDifference < 0.0)) {
    let displacement = rotatedDifference + translationDifference;
    let motionError = getAdditionRoundingError(current, -previous, rotatedDifference) +
      getAdditionRoundingError(currentTranslation, -previousTranslation, translationDifference);
    if (motionError != 0.0) {
      let residual = motionError + correction;
      if (displacement == 0.0) { return residual / elapsed; }
      return (displacement + residual) / elapsed;
    }
  }
  if (correction == 0.0) {
    return differenceRate(rotatedDifference, -translationDifference, elapsed);
  }
  if (differenceMayOverflow(rotatedDifference, -translationDifference)) {
    let halfDifference = scaleDownFloat32(rotatedDifference, 1u) + scaleDownFloat32(translationDifference, 1u);
    return (halfDifference + correction * 0.5) / (elapsed * 0.5);
  }
  return ((rotatedDifference + translationDifference) + correction) / elapsed;
}
`;

export function getVelocityBody(frameCount: number, hasPoses: boolean): string {
  return /* wgsl */ `
  let destination = velocityOffset + index * 3u;
  velocity[destination] = getQuietNaN();
  velocity[destination + 1u] = getQuietNaN();
  velocity[destination + 2u] = getQuietNaN();
  velocityValidity[velocityValidityOffset + index] = 0u;
  if ((metadata[metadataOffset] & ${OBJECT_TRACKS_3D_INVALID_STAMPS}u) != 0u ||
      validity[validityOffset + index] == 0u) { return; }
  let precedingCount = prefixes[prefixesOffset + index];
  if (precedingCount == 0u) { return; }
  let predecessor = observedRows[observedRowsOffset + precedingCount - 1u];
  if (predecessor / ${frameCount}u != index / ${frameCount}u) { return; }
  let frame = index % ${frameCount}u;
  let previousFrame = predecessor % ${frameCount}u;
  let elapsed = timeWordsDifferenceToF32(readFrameTime(frame), readFrameTime(previousFrame)) * 0.000001;
  if (!(elapsed > 0.0)) { return; }
  let current = mediansOffset + ${hasPoses ? 6 : 3}u * index;
  let previous = mediansOffset + ${hasPoses ? 6 : 3}u * predecessor;
  ${
    hasPoses
      ? /* wgsl */ `
  let translation = readFrameTranslation(frame);
  let previousTranslation = readFrameTranslation(previousFrame);
  let rate = vec3f(
    worldDifferenceRate(medians[current], medians[previous], translation.x, previousTranslation.x, medians[current + 3u], medians[previous + 3u], elapsed),
    worldDifferenceRate(medians[current + 1u], medians[previous + 1u], translation.y, previousTranslation.y, medians[current + 4u], medians[previous + 4u], elapsed),
    worldDifferenceRate(medians[current + 2u], medians[previous + 2u], translation.z, previousTranslation.z, medians[current + 5u], medians[previous + 5u], elapsed)
  );
  `
      : /* wgsl */ `
  let rate = vec3f(
    differenceRate(medians[current], medians[previous], elapsed),
    differenceRate(medians[current + 1u], medians[previous + 1u], elapsed),
    differenceRate(medians[current + 2u], medians[previous + 2u], elapsed)
  );
  `
  }
  if (!isFinitePosition(rate)) { return; }
  velocity[destination] = rate.x;
  velocity[destination + 1u] = rate.y;
  velocity[destination + 2u] = rate.z;
  velocityValidity[velocityValidityOffset + index] = 1u;
`;
}
