// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../object-boxes-3d/object-box-record';
import {
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  GPU_MULTI_CAMERA_VISIBILITY,
  REPORT_HEADER_WORDS,
  TRACK_STATE_LAST_ORDINAL
} from './multi-camera-association-layout';

export const GROUP_DECLARATIONS = /* wgsl */ `
fn groupStart(row: u32) -> u32 {
  return groupsOffset + GROUP_HEADER_WORDS + row * GROUP_WORDS;
}

fn groupResidual(start: u32) -> vec3<f32> {
  let offset = start + 7u + CAMERA_COUNT;
  return bitcast<vec3<f32>>(vec3<u32>(groups[offset], groups[offset + 1u], groups[offset + 2u]));
}

fn groupPoint(start: u32) -> vec3<f32> {
  return vec3<f32>(
    bitcast<f32>(groups[start + 4u]), bitcast<f32>(groups[start + 5u]),
    bitcast<f32>(groups[start + 6u])
  );
}
`;

export const GROUP_MUTATION_DECLARATIONS = /* wgsl */ `
fn storeGroupResidual(start: u32, residual: vec3<f32>) {
  let offset = start + 7u + CAMERA_COUNT;
  let words = bitcast<vec3<u32>>(residual);
  groups[offset] = words.x;
  groups[offset + 1u] = words.y;
  groups[offset + 2u] = words.z;
}

fn readMergeMembers(keep: u32, remove: u32, members: ptr<function, array<u32, CAMERA_COUNT>>) -> bool {
  for (var leftCamera = 0u; leftCamera < CAMERA_COUNT; leftCamera++) {
    let leftMember = groups[keep + 7u + leftCamera];
    let rightAtLeftCamera = groups[remove + 7u + leftCamera];
    (*members)[leftCamera] = select(rightAtLeftCamera, leftMember, leftMember != MISSING);
    if (leftMember == MISSING) { continue; }
    if (rightAtLeftCamera != MISSING) { return false; }
    for (var rightCamera = 0u; rightCamera < CAMERA_COUNT; rightCamera++) {
      let rightMember = groups[remove + 7u + rightCamera];
      if (rightMember == MISSING) { continue; }
      let edgeRow = min(leftMember, rightMember) * DETECTION_COUNT + max(leftMember, rightMember);
      let pairCost = edgeCosts[edgeCostsOffset + edgeRow];
      if (pairCost == MISSING || pairCost == DLT_EXHAUSTED) { return false; }
    }
  }
  return true;
}

fn writeMergedGroup(
  keepRow: u32, removeRow: u32, members: ptr<function, array<u32, CAMERA_COUNT>>, fit: CenterFit
) {
  let keep = groupStart(keepRow);
  let remove = groupStart(removeRow);
  let leftDescriptor = groups[keep + 3u];
  let rightDescriptor = groups[remove + 3u];
  if (leftDescriptor == MISSING) {
    groups[keep + 3u] = rightDescriptor;
  } else if (rightDescriptor != MISSING) {
    let leftScore = readObservation(leftDescriptor).score;
    let rightScore = readObservation(rightDescriptor).score;
    if (rightScore > leftScore || (rightScore == leftScore && rightDescriptor < leftDescriptor)) {
      groups[keep + 3u] = rightDescriptor;
    }
  }
  if (groups[keep + 2u] == MISSING) { groups[keep + 2u] = groups[remove + 2u]; }
  groups[keep + 1u] += groups[remove + 1u];
  groups[keep + 4u] = bitcast<u32>(fit.center.point.x);
  groups[keep + 5u] = bitcast<u32>(fit.center.point.y);
  groups[keep + 6u] = bitcast<u32>(fit.center.point.z);
  storeGroupResidual(keep, fit.center.residual);
  for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
    let member = (*members)[cameraIndex];
    groups[keep + 7u + cameraIndex] = member;
    if (member != MISSING) { groups[groupStart(member)] = keepRow; }
  }
}
`;

export const GROUP_BODY = /* wgsl */ `
var invalidCount = 0u;
var iterationLimitReached = 0u;
var candidateOverflow = 0u;
var validFrame = parametersValid();
for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
  let validity = readCameraValidity(cameraIndex);
  validFrame = validFrame && (validity == CAMERA_UNAVAILABLE ||
    (validity == CAMERA_AVAILABLE && validCamera(readCamera(cameraIndex))));
}
for (var row = 0u; row < DETECTION_COUNT; row++) {
  let observation = readObservation(row);
  let start = groupStart(row);
  let hasPoint = (observation.flags & HAS_POINT) != 0u;
  let usable = (observation.flags & GEOMETRY) != 0u;
  candidateOverflow |= u32((observation.flags & BOX_CANDIDATE_OVERFLOW) != 0u);
  validFrame = validFrame && (observation.flags & BOX_INPUT_INCOMPLETE) == 0u;
  invalidCount += select(0u, 1u, (observation.flags & MALFORMED) != 0u);
  groups[start] = select(MISSING, row, usable);
  groups[start + 1u] = select(0u, 1u, usable);
  groups[start + 2u] = observation.classId;
  groups[start + 3u] = select(MISSING, row, (observation.flags & HAS_EMBEDDING) != 0u);
  groups[start + 4u] = select(MISSING_FLOAT, bitcast<u32>(observation.center.point.x), hasPoint);
  groups[start + 5u] = select(MISSING_FLOAT, bitcast<u32>(observation.center.point.y), hasPoint);
  groups[start + 6u] = select(MISSING_FLOAT, bitcast<u32>(observation.center.point.z), hasPoint);
  storeGroupResidual(start, observation.center.residual);
  for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
    groups[start + 7u + cameraIndex] = select(MISSING, row, usable && cameraIndex == observation.cameraIndex);
  }
}

for (var edge = 0u; edge < DETECTION_COUNT * DETECTION_COUNT; edge++) {
  let key = orderedCosts[orderedCostsOffset + edge];
  if (key >= DLT_EXHAUSTED) {
    iterationLimitReached |= select(0u, 1u, key == DLT_EXHAUSTED);
    break;
  }
  let pair = orderedRows[orderedRowsOffset + edge];
  let sourceLeft = groups[groupStart(pair / DETECTION_COUNT)];
  let sourceRight = groups[groupStart(pair % DETECTION_COUNT)];
  if (sourceLeft == sourceRight) { continue; }
  let keepRow = min(sourceLeft, sourceRight);
  let removeRow = max(sourceLeft, sourceRight);
  let keep = groupStart(keepRow);
  let remove = groupStart(removeRow);
  var members: array<u32, CAMERA_COUNT>;
  if (!readMergeMembers(keep, remove, &members)) { continue; }
  let fit = fitMembers(members);
  if (fit.code != FIT_VALID) {
    iterationLimitReached |= select(0u, 1u, fit.code == FIT_EXHAUSTED);
    continue;
  }
  writeMergedGroup(keepRow, removeRow, &members, fit);
}

// Finite edges localize groups first. A bearing with only uninformative edges can then
// join a localized group, if both its prior projection and the all-view refit pass.
for (var row = 0u; row < DETECTION_COUNT; row++) {
  let singleStart = groupStart(row);
  if (groups[singleStart] != row || groups[singleStart + 1u] != 1u ||
      finitePoint(groupPoint(singleStart))) { continue; }
  let observation = readObservation(row);
  var bestRow = MISSING;
  var bestCost = 2.0;
  var bestFit = failedFit(FIT_REJECTED);
  var bestMembers: array<u32, CAMERA_COUNT>;
  for (var root = 0u; root < DETECTION_COUNT; root++) {
    let localized = groupStart(root);
    if (groups[localized] != root) { continue; }
    let point = groupPoint(localized);
    if (!finitePoint(point)) { continue; }
    let cost = reprojectionCost(observation, SplitCenter(point, groupResidual(localized)));
    if (cost < 0.0 || cost >= bestCost) { continue; }
    var members: array<u32, CAMERA_COUNT>;
    if (!readMergeMembers(localized, singleStart, &members)) { continue; }
    let fit = fitMembers(members);
    iterationLimitReached |= u32(fit.code == FIT_EXHAUSTED);
    if (fit.code != FIT_VALID) { continue; }
    bestFit = fit;
    bestMembers = members;
    bestRow = root;
    bestCost = cost;
  }
  if (bestRow != MISSING) {
    writeMergedGroup(min(row, bestRow), max(row, bestRow), &bestMembers, bestFit);
  }
}
groups[groupsOffset] = invalidCount;
groups[groupsOffset + 1u] = iterationLimitReached;
groups[groupsOffset + 2u] = u32(validFrame);
groups[groupsOffset + 3u] = candidateOverflow;
`;

export const STATE_DECLARATIONS = /* wgsl */ `
fn stateStart(slot: u32) -> u32 {
  return stateOffset + STATE_HEADER_WORDS + slot * STATE_WORDS;
}

fn statePoint(start: u32) -> vec3<f32> {
  return vec3<f32>(
    bitcast<f32>(state[start + 4u]), bitcast<f32>(state[start + 5u]),
    bitcast<f32>(state[start + 6u])
  );
}

fn stateResidual(start: u32) -> vec3<f32> {
  if (!HAS_STATE_RESIDUAL) { return vec3<f32>(0.0); }
  let offset = start + 7u + EMBEDDING_DIMENSION;
  return bitcast<vec3<f32>>(vec3<u32>(state[offset], state[offset + 1u], state[offset + 2u]));
}
`;

export const TRACK_COST_BODY = /* wgsl */ `
trackEdges[trackEdgesOffset + index] = index;
trackCosts[trackCostsOffset + index] = MISSING;
if (!parametersValid() || settings[settingsOffset + 7u] != 0u) { return; }
let row = index / TRACK_CAPACITY;
let slot = index % TRACK_CAPACITY;
let group = groupStart(row);
let track = stateStart(slot);
if (groups[group] != row || state[track] == 0u ||
    !classCompatible(groups[group + 2u], state[track + 1u])) { return; }
let misses = state[track + 2u];
let maximumMisses = maximumMissedFrames();
// The current frame can supply a match. Only intervening frames count in this gate.
if (misses > maximumMisses || frameGap() - 1u > maximumMisses - misses) { return; }
let point = groupPoint(group);
let previous = SplitCenter(statePoint(track), stateResidual(track));
var geometryCost = -1.0;
if (finitePoint(point)) {
  geometryCost = membersDistanceCost(SplitCenter(point, groupResidual(group)), previous);
} else {
  // An unlocalized root can only be one bearing. It updates membership without moving the track.
  geometryCost = reprojectionCost(readObservation(row), previous);
}
if (geometryCost < 0.0) { return; }
let descriptor = groups[group + 3u];
var descriptorCost = 0.0;
if (descriptor != MISSING && state[track + 3u] != 0u) {
  var cosine = 0.0;
  for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
    cosine += features[featuresOffset + descriptor * EMBEDDING_DIMENSION + component] *
              bitcast<f32>(state[track + 7u + component]);
  }
  descriptorCost = appearanceCost(clamp(cosine, -1.0, 1.0));
  if (descriptorCost < 0.0) { return; }
}
trackCosts[trackCostsOffset + index] = bitcast<u32>(geometryCost + descriptorCost);
`;

export const REPORT_DECLARATIONS = /* wgsl */ `
fn matchByGroup(row: u32) -> u32 {
  return reportOffset + REPORT_HEADER_WORDS + row;
}

fn groupByTrack(slot: u32) -> u32 {
  return reportOffset + REPORT_HEADER_WORDS + DETECTION_COUNT + slot;
}
`;

export const UPDATE_DECLARATIONS = /* wgsl */ `
fn applyGroup(row: u32, slot: u32) {
  let group = groupStart(row);
  let track = stateStart(slot);
  if (groups[group + 2u] != MISSING) { state[track + 1u] = groups[group + 2u]; }
  state[track + 2u] = 0u;
  if (finitePoint(groupPoint(group))) {
    state[track + 4u] = groups[group + 4u];
    state[track + 5u] = groups[group + 5u];
    state[track + 6u] = groups[group + 6u];
    if (HAS_STATE_RESIDUAL) {
      let offset = track + 7u + EMBEDDING_DIMENSION;
      let residual = bitcast<vec3<u32>>(groupResidual(group));
      state[offset] = residual.x;
      state[offset + 1u] = residual.y;
      state[offset + 2u] = residual.z;
    }
  }
  let descriptor = groups[group + 3u];
  if (descriptor != MISSING) {
    state[track + 3u] = 1u;
    for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
      state[track + 7u + component] =
        bitcast<u32>(features[featuresOffset + descriptor * EMBEDDING_DIMENSION + component]);
    }
  }
  report[matchByGroup(row)] = slot;
  report[groupByTrack(slot)] = row;
}
`;

export function getUpdateBody(hasInputComplete: boolean): string {
  return /* wgsl */ `
for (var row = 0u; row < DETECTION_COUNT; row++) {
  report[matchByGroup(row)] = MISSING;
}
for (var slot = 0u; slot < TRACK_CAPACITY; slot++) {
  report[groupByTrack(slot)] = MISSING;
}
let settingsValid = parametersValid();
var dropped = 0u;
if (settingsValid) {
  if (settings[settingsOffset + 7u] != 0u) {
    state[stateOffset + ${TRACK_STATE_LAST_ORDINAL}u] = 0u;
    for (var slot = 0u; slot < TRACK_CAPACITY; slot++) { state[stateStart(slot)] = 0u; }
  }
  // Stable sort payload order gives the group row and then the track-slot tie break.
  for (var edge = 0u; edge < DETECTION_COUNT * TRACK_CAPACITY; edge++) {
    if (orderedCosts[orderedCostsOffset + edge] == MISSING) { break; }
    let pair = orderedRows[orderedRowsOffset + edge];
    let row = pair / TRACK_CAPACITY;
    let slot = pair % TRACK_CAPACITY;
    if (report[matchByGroup(row)] == MISSING && report[groupByTrack(slot)] == MISSING) {
      applyGroup(row, slot);
    }
  }
  for (var slot = 0u; slot < TRACK_CAPACITY; slot++) {
    let track = stateStart(slot);
    if (state[track] == 0u || report[groupByTrack(slot)] != MISSING) { continue; }
    let misses = state[track + 2u];
    let maximumMisses = maximumMissedFrames();
    if (misses > maximumMisses || frameGap() > maximumMisses - misses) {
      state[track] = 0u;
    } else {
      state[track + 2u] = misses + frameGap();
    }
  }

  var emptySlot = 0u;
  for (var row = 0u; row < DETECTION_COUNT; row++) {
    let group = groupStart(row);
    if (groups[group] != row || report[matchByGroup(row)] != MISSING ||
        !finitePoint(groupPoint(group))) { continue; }
    for (; emptySlot < TRACK_CAPACITY; emptySlot++) {
      if (state[stateStart(emptySlot)] == 0u) { break; }
    }
    let lastOrdinal = state[stateOffset + ${TRACK_STATE_LAST_ORDINAL}u];
    if (emptySlot == TRACK_CAPACITY || lastOrdinal == MISSING) {
      dropped++;
      continue;
    }
    let track = stateStart(emptySlot);
    state[stateOffset + ${TRACK_STATE_LAST_ORDINAL}u] = lastOrdinal + 1u;
    state[track] = lastOrdinal + 1u;
    state[track + 1u] = MISSING;
    state[track + 3u] = 0u;
    applyGroup(row, emptySlot);
    emptySlot++;
  }
}
var liveCount = 0u;
for (var slot = 0u; slot < TRACK_CAPACITY; slot++) {
  liveCount += select(0u, 1u, state[stateStart(slot)] != 0u);
}
var unresolvedCount = 0u;
for (var row = 0u; row < DETECTION_COUNT; row++) {
  let root = groups[groupStart(row)];
  if (root != MISSING) {
    unresolvedCount += select(0u, 1u, report[matchByGroup(root)] == MISSING);
  }
}
let invalidCount = groups[groupsOffset];
let limitReached = groups[groupsOffset + 1u];
let candidateOverflow = groups[groupsOffset + 3u];
let upstreamComplete = ${hasInputComplete ? 'sourceComplete[sourceCompleteOffset] == 1u' : 'true'};
let complete = groups[groupsOffset + 2u] == 1u && upstreamComplete &&
  candidateOverflow == 0u && dropped == 0u && unresolvedCount == 0u &&
  invalidCount == 0u && limitReached == 0u;
report[reportOffset] = liveCount;
report[reportOffset + 1u] = liveCount + dropped;
report[reportOffset + 2u] = u32(dropped != 0u);
report[reportOffset + 3u] = invalidCount;
report[reportOffset + 4u] = unresolvedCount;
report[reportOffset + 5u] = limitReached;
report[reportOffset + 6u] = u32(complete);
report[reportOffset + 7u] = 1u - limitReached;
report[reportOffset + 8u] = candidateOverflow;
report[reportOffset + ${REPORT_HEADER_WORDS - 1}u] = select(MISSING_FLOAT, settings[settingsOffset + 5u], settingsValid);
`;
}

export const PUBLISH_IDS_BODY = /* wgsl */ `
let root = groups[groupStart(index)];
var objectId = MISSING;
if (root != MISSING) {
  let slot = report[matchByGroup(root)];
  if (slot != MISSING) { objectId = state[stateStart(slot)] - 1u; }
}
objectIds[objectIdsOffset + index] = objectId;
validity[validityOffset + index] = u32(objectId != MISSING);
`;

export const PUBLISH_TRACKS_BODY = /* wgsl */ `
let track = stateStart(index);
let destination = tracksOffset + index * ${GPU_MULTI_CAMERA_TRACK_LAYOUT.strideWords}u;
let live = state[track] != 0u;
let root = report[groupByTrack(index)];
var observationCount = 0u;
var centerUpdated = false;
if (root != MISSING) {
  let group = groupStart(root);
  observationCount = groups[group + 1u];
  centerUpdated = finitePoint(groupPoint(group));
}
tracks[destination] = select(MISSING, state[track] - 1u, live);
tracks[destination + 1u] = select(MISSING, state[track + 1u], live);
tracks[destination + 2u] = select(0u, state[track + 2u], live);
tracks[destination + 3u] = select(MISSING_FLOAT, state[track + 4u], live);
tracks[destination + 4u] = select(MISSING_FLOAT, state[track + 5u], live);
tracks[destination + 5u] = select(MISSING_FLOAT, state[track + 6u], live);
tracks[destination + 6u] = observationCount;
tracks[destination + 7u] = u32(centerUpdated);
`;

// Call after checking the half-open image bounds.
export const NEAREST_IMAGE_CELL_WGSL = /* wgsl */ `
fn nearestImageCell(pixel: f32) -> u32 {
  let lower = floor(pixel);
  // Adding 0.5 before floor can round a pixel up to the adjacent cell.
  return u32(lower + select(0.0, 1.0, pixel - lower >= 0.5));
}
`;

export function getPublishVisibilityBody(
  cameraIndex: number,
  width: number,
  height: number,
  hasDepth: boolean
): string {
  const visibility = GPU_MULTI_CAMERA_VISIBILITY;
  return /* wgsl */ `
let destination = index * CAMERA_COUNT + ${cameraIndex}u;
let track = stateStart(index);
let root = report[groupByTrack(index)];
var member = MISSING;
if (root != MISSING) { member = groups[groupStart(root) + 7u + ${cameraIndex}u]; }
membership[membershipOffset + destination] = member;

var code = ${visibility.unavailable}u;
let camera = readCamera(${cameraIndex}u);
let toleranceWord = report[reportOffset + ${REPORT_HEADER_WORDS - 1}u];
if (member != MISSING) {
  code = ${visibility.observed}u;
} else if (state[track] != 0u && readCameraValidity(${cameraIndex}u) == CAMERA_AVAILABLE && validCamera(camera) && toleranceWord != MISSING_FLOAT) {
  let localPoint = cameraPoint(camera, SplitCenter(statePoint(track), stateResidual(track)));
  code = ${visibility.outsideImage}u;
  if (localPoint.z > 0.0) {
    let pixel = project(camera, localPoint);
    let size = vec2<u32>(${width}u, ${height}u);
    if (inImage(pixel, vec2<f32>(size))) {
      code = ${visibility.unobserved}u;
      ${
        hasDepth
          ? /* wgsl */ `
      let nearest = vec2<u32>(nearestImageCell(pixel.x), nearestImageCell(pixel.y));
      let depthRow = nearest.y * size.x + nearest.x;
      let depth = occlusionDepth[occlusionDepthOffset + depthRow];
      if (isFiniteValue(depth) && depth > 0.0 && localPoint.z - depth > bitcast<f32>(toleranceWord)) {
        code = ${visibility.centerOccluded}u;
      }`
          : ''
      }
    }
  }
}
visibilityOut[visibilityOutOffset + destination] = code;
`;
}

export function getGatherBoxesBody(
  cameraIndex: number,
  firstRow: number,
  hasBoxRecords: boolean
): string {
  return /* wgsl */ `
let row = ${firstRow}u + index;
let destination = gatheredOffset + row * ${BOX.strideWords}u;
poseIndices[poseIndicesOffset + row] = ${cameraIndex}u;
${
  hasBoxRecords
    ? /* wgsl */ `
let root = groups[groupStart(row)];
if (root != MISSING && (observations[observationsOffset + row * OBSERVATION_WORDS + 1u] & HAS_POINT) != 0u) {
  let slot = report[matchByGroup(root)];
  if (slot != MISSING) {
    let source = sourceBoxesOffset + index * ${BOX.strideWords}u;
    for (var word = 0u; word < ${BOX.strideWords}u; word++) {
      gathered[destination + word] = sourceBoxes[source + word];
    }
    gathered[destination + ${BOX.objectId}u] = state[stateStart(slot)] - 1u;
    return;
  }
}`
    : ''
}
for (var word = 0u; word < ${BOX.strideWords}u; word++) {
  gathered[destination + word] = 0u;
}
gathered[destination + ${BOX.objectId}u] = MISSING;
gathered[destination + ${BOX.status}u] = ${BOX_STATUS.tooFewPoints}u;
`;
}

export const PUBLISH_BOXES_BODY = /* wgsl */ `
let ordinal = state[stateStart(index)];
let destination = trackBoxesOffset + index * ${BOX.strideWords}u;
if (ordinal != 0u) {
  let count = min(mergedCount[mergedCountOffset], DETECTION_COUNT);
  for (var row = 0u; row < count; row++) {
    let source = mergedBoxesOffset + row * ${BOX.strideWords}u;
    let status = mergedBoxes[source + ${BOX.status}u];
    if (mergedBoxes[source + ${BOX.objectId}u] != ordinal - 1u ||
        (status != ${BOX_STATUS.ok}u && status != ${BOX_STATUS.partial}u) ||
        !isFiniteValue(bitcast<f32>(mergedBoxes[source + ${BOX.center}u]))) { continue; }
    for (var word = 0u; word < ${BOX.strideWords}u; word++) {
      trackBoxes[destination + word] = mergedBoxes[source + word];
    }
    return;
  }
  for (var row = 0u; row < DETECTION_COUNT; row++) {
    let source = transformedBoxesOffset + row * ${BOX.strideWords}u;
    if (transformedBoxes[source + ${BOX.objectId}u] != ordinal - 1u ||
        isFiniteValue(bitcast<f32>(transformedBoxes[source + ${BOX.center}u]))) { continue; }
    for (var word = 0u; word < ${BOX.strideWords}u; word++) {
      trackBoxes[destination + word] = select(transformedBoxes[source + word], MISSING_FLOAT,
        word >= ${BOX.center}u && word <= ${BOX.yaw}u);
    }
    trackBoxes[destination + ${BOX.status}u] = ${BOX_STATUS.degenerate}u;
    trackBoxes[destination + ${BOX.confidence}u] = 0u;
    return;
  }
}
for (var word = 0u; word < ${BOX.strideWords}u; word++) {
  let geometryWord = word <= ${BOX.yaw}u || (word >= ${BOX.up}u && word < ${BOX.up + 3}u);
  trackBoxes[destination + word] = select(0u, MISSING_FLOAT, geometryWord);
}
trackBoxes[destination + ${BOX.objectId}u] = MISSING;
trackBoxes[destination + ${BOX.classId}u] = MISSING;
trackBoxes[destination + ${BOX.status}u] = ${BOX_STATUS.tooFewPoints}u;
`;
