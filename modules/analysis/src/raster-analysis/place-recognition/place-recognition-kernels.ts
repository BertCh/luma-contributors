// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {VIEW_EXACT_SUM_WGSL} from '../cross-view-point-query/view-exact-sum-wgsl';
import {
  MAXIMUM_POWER,
  MINIMUM_POWER,
  MISSING_DATABASE_SLOT,
  PLACE_RECOGNITION_WORKGROUP_SIZE
} from './place-recognition-parameters';

const WORKGROUP_REDUCTION_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const LANE_COUNT = ${PLACE_RECOGNITION_WORKGROUP_SIZE}u;
var<workgroup> laneValues: array<f32, LANE_COUNT>;
var<workgroup> laneCounts: array<vec2u, LANE_COUNT>;

fn reduceMaximumAndCounts(lane: u32) {
  for (var stride = LANE_COUNT / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      laneValues[lane] = max(laneValues[lane], laneValues[lane + stride]);
      laneCounts[lane] += laneCounts[lane + stride];
    }
    workgroupBarrier();
  }
}

fn reduceSum(lane: u32) {
  for (var stride = LANE_COUNT / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      laneValues[lane] += laneValues[lane + stride];
    }
    workgroupBarrier();
  }
}

fn getScaleDivisor(maximum: f32) -> f32 {
  // Keep both the divisor and its reciprocal normal on reciprocal-lowering backends.
  return clamp(maximum, bitcast<f32>(0x00800000u), bitcast<f32>(0x7e800000u));
}
`;

export const POOL_DECLARATIONS = /* wgsl */ `
${WORKGROUP_REDUCTION_WGSL}
override PATCH_COUNT: u32;
override EMBEDDING_WIDTH: u32;
`;

export function getPoolBody(hasPatchValidity: boolean): string {
  const keepPatch = hasPatchValidity
    ? 'if (patchValidity[patchValidityOffset + patchIndex] == 0u) { continue; }'
    : '';
  return /* wgsl */ `
let channel = workgroupIndex;
let lane = localInvocationIndex;
let power = bitcast<f32>(parameters[parametersOffset + 2u]);
let validInput = isFiniteValue(power) && power >= ${MINIMUM_POWER}.0 &&
  power <= ${MAXIMUM_POWER}.0;
var laneMaximum = 0.0;
var validCount = 0u;
var invalidCount = 0u;
if (validInput) {
  for (var patchIndex = lane; patchIndex < PATCH_COUNT; patchIndex += LANE_COUNT) {
    ${keepPatch}
    let value = patchEmbeddings[patchEmbeddingsOffset + patchIndex * EMBEDDING_WIDTH + channel];
    if (!isFiniteValue(value)) {
      invalidCount++;
      continue;
    }
    laneMaximum = max(laneMaximum, value);
    validCount++;
  }
}
laneValues[lane] = laneMaximum;
laneCounts[lane] = vec2u(validCount, invalidCount);
workgroupBarrier();
reduceMaximumAndCounts(lane);
let channelMaximum = laneValues[0];
let counts = laneCounts[0];
// All lanes must capture the maximum before the power-sum pass reuses laneValues.
workgroupBarrier();

var powerSum = 0.0;
if (counts.x != 0u && counts.y == 0u && channelMaximum > 0.0) {
  let divisor = getScaleDivisor(channelMaximum);
  let scaledMaximum = channelMaximum / divisor;
  for (var patchIndex = lane; patchIndex < PATCH_COUNT; patchIndex += LANE_COUNT) {
    ${keepPatch}
    let value = patchEmbeddings[patchEmbeddingsOffset + patchIndex * EMBEDDING_WIDTH + channel];
    let scaledValue = (max(value, 0.0) / divisor) / scaledMaximum;
    powerSum += pow(scaledValue, power);
  }
}
laneValues[lane] = powerSum;
workgroupBarrier();
reduceSum(lane);

if (lane == 0u) {
  var result = getNaN();
  if (counts.x != 0u && counts.y == 0u) {
    result = 0.0;
    if (channelMaximum > 0.0) {
      let meanPower = clamp(laneValues[0] / f32(counts.x), 0.0, 1.0);
      result = channelMaximum * pow(meanPower, 1.0 / power);
    }
  }
  pooled[pooledOffset + channel] = result;
}
`;
}

export const NORMALIZE_DECLARATIONS = /* wgsl */ `
${WORKGROUP_REDUCTION_WGSL}
override DIMENSIONS: u32;
`;

export function getNormalizeBody(hasSourceValidity: boolean): string {
  const sourceValid = hasSourceValidity ? 'sourceValidity[sourceValidityOffset] != 0u' : 'true';
  return /* wgsl */ `
let lane = localInvocationIndex;
var laneMaximum = 0.0;
var invalidCount = 0u;
for (var channel = lane; channel < DIMENSIONS; channel += LANE_COUNT) {
  let value = sourceDescriptor[sourceDescriptorOffset + channel];
  if (isFiniteValue(value)) {
    laneMaximum = max(laneMaximum, abs(value));
  } else {
    invalidCount++;
  }
}
laneValues[lane] = laneMaximum;
laneCounts[lane] = vec2u(0u, invalidCount);
workgroupBarrier();
reduceMaximumAndCounts(lane);
let maximum = laneValues[0];
let hasSignal = maximum > 0.0 && laneCounts[0].y == 0u && ${sourceValid};
let divisor = getScaleDivisor(maximum);
workgroupBarrier();

var squaredSum = 0.0;
if (hasSignal) {
  for (var channel = lane; channel < DIMENSIONS; channel += LANE_COUNT) {
    let value = sourceDescriptor[sourceDescriptorOffset + channel] / divisor;
    squaredSum += value * value;
  }
}
laneValues[lane] = squaredSum;
workgroupBarrier();
reduceSum(lane);

let lengthScaled = sqrt(laneValues[0]);
let usable = lengthScaled > 0.0 && isFiniteValue(lengthScaled);
for (var channel = lane; channel < DIMENSIONS; channel += LANE_COUNT) {
  var result = getNaN();
  if (usable) {
    result = (sourceDescriptor[sourceDescriptorOffset + channel] / divisor) / lengthScaled;
  }
  descriptor[descriptorOffset + channel] = result;
}
if (lane == 0u) {
  validity[validityOffset] = select(0u, 1u, usable);
}
`;
}

export const CENTER_BODY = /* wgsl */ `
centered[centeredOffset + index] = descriptor[descriptorOffset + index] - mean[meanOffset + index];
`;

export const WHITENING_SIGN_RECOVERY_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${VIEW_EXACT_SUM_WGSL}
override EMBEDDING_WIDTH: u32;
`;

export const WHITENING_SIGN_RECOVERY_BODY = /* wgsl */ `
let destination = projectedOffset + index;
let projectedValue = projected[destination];
if (!isFiniteValue(projectedValue)) { return; }
let row = projectionMatrixOffset + index * EMBEDDING_WIDTH;
var magnitude = 0.0;
for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
  magnitude += abs(projectionMatrix[row + channel] * centered[centeredOffset + channel]);
}
// The channel-order dot has at most (width + 1) roundings along any term.
// Four unit roundoffs per step cover both sums, plus a floor for flushed products.
let error = magnitude * (0x1p-22 * f32(EMBEDDING_WIDTH + 1u)) + 0x1p-115;
if (abs(projectedValue) > error) { return; }
var exact: ViewExactSum;
for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
  let coefficient = projectionMatrix[row + channel];
  let value = centered[centeredOffset + channel];
  if (!isFiniteValue(coefficient) || !isFiniteValue(value)) { return; }
  addViewExactProduct(&exact, coefficient, value);
}
let recovered = getFrameDyadicValue(getViewExactSum(exact));
// Preserve the original matmul bits whenever it has the correct nonzero sign.
if (sign(projectedValue) != sign(recovered)) {
  projected[destination] = recovered;
}
`;

export const DATABASE_DECLARATIONS = /* wgsl */ `
override DATABASE_CAPACITY: u32;
const MISSING_DATABASE_SLOT = ${MISSING_DATABASE_SLOT}u;
`;

const FRAME_INDEX_DECLARATIONS = /* wgsl */ `
// Storage is low word first. The shared integer helpers take the high word first.
fn getFrameIndexHighLow() -> vec2u {
  return vec2u(
    frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u],
    frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u]
  );
}
`;

export const FRAME_INDEX_COMPARISON_DECLARATIONS = /* wgsl */ `
${DATABASE_DECLARATIONS}
${FRAME_INDEX_DECLARATIONS}
${UINT64_WGSL}
`;

export function getPrepareQueryBody(hasSourceCertificate: boolean): string {
  const sourceCertified = hasSourceCertificate
    ? 'patchComplete[patchCompleteOffset] == 1u'
    : 'false';
  return /* wgsl */ `
let frameIndex = getFrameIndexHighLow();
let insertKeyframe = parameters[parametersOffset + 1u];
let powerWord = parameters[parametersOffset + 2u];
let liveCount = databaseState[databaseStateOffset];
let nextSlot = databaseState[databaseStateOffset + 1u];
let lastFrameIndex = vec2u(databaseState[databaseStateOffset + 3u], databaseState[databaseStateOffset + 2u]);
let statePowerWord = databaseState[databaseStateOffset + 4u];
let validState = liveCount <= DATABASE_CAPACITY && nextSlot < DATABASE_CAPACITY &&
  (liveCount == DATABASE_CAPACITY || nextSlot == liveCount);
let validEpoch = liveCount == 0u || statePowerWord == powerWord;
let validOrder = insertKeyframe == 0u || liveCount == 0u || isLessUint64(lastFrameIndex, frameIndex);
let ready = validity[validityOffset] != 0u && validState && validEpoch && validOrder &&
  insertKeyframe <= 1u;
let certified = ready && ${sourceCertified};
queryAction[queryActionOffset] = select(0u, 1u, ready);
queryAction[queryActionOffset + 1u] = select(MISSING_DATABASE_SLOT, nextSlot, certified && insertKeyframe == 1u);
queryAction[queryActionOffset + 2u] = select(0u, 1u, certified);
queryAction[queryActionOffset + 3u] = select(0u, nextSlot, ready && liveCount == DATABASE_CAPACITY);
`;
}

export const FILTER_BODY = /* wgsl */ `
var eligible = false;
let liveCount = databaseState[databaseStateOffset];
if (index < liveCount && queryAction[queryActionOffset] != 0u) {
  let frameIndex = getFrameIndexHighLow();
  let row = frameIndicesOffset + index * 2u;
  let pastFrameIndex = vec2u(frameIndices[row + 1u], frameIndices[row]);
  if (isLessUint64(pastFrameIndex, frameIndex)) {
    let age = subtractUint64(frameIndex, pastFrameIndex);
    eligible = isLessUint64(vec2u(0u, parameters[parametersOffset]), age);
  }
}
eligibility[eligibilityOffset + index] = select(0u, 1u, eligible);
// Slots before the first wrap are already chronological. In a full ring nextSlot is oldest.
let oldestSlot = queryAction[queryActionOffset + 3u];
chronologicalRanks[chronologicalRanksOffset + index] =
  (index + DATABASE_CAPACITY - oldestSlot) % DATABASE_CAPACITY;
`;

export const GATHER_FRAME_INDICES_BODY = /* wgsl */ `
let rank = rankedMatches[rankedMatchesOffset + index];
var frameIndex = vec2u(0u);
if (rank < DATABASE_CAPACITY) {
  let slot = (rank + queryAction[queryActionOffset + 3u]) % DATABASE_CAPACITY;
  let source = frameIndicesOffset + slot * 2u;
  frameIndex = vec2u(frameIndices[source], frameIndices[source + 1u]);
}
let destination = resultIdsOffset + index * 2u;
resultIds[destination] = frameIndex.x;
resultIds[destination + 1u] = frameIndex.y;
`;

export const PUBLISH_STATUS_DECLARATIONS = /* wgsl */ `
override RESULT_CAPACITY: u32;
`;

export const PUBLISH_STATUS_BODY = /* wgsl */ `
let returned = resultCount[resultCountOffset];
let eligible = requiredCount[requiredCountOffset];
overflow[overflowOffset] = select(0u, 1u, eligible > RESULT_CAPACITY);
complete[completeOffset] = select(
  0u, 1u, queryAction[queryActionOffset + 2u] == 1u && returned == min(eligible, RESULT_CAPACITY)
);
`;

export const COMMIT_DECLARATIONS = /* wgsl */ `
${DATABASE_DECLARATIONS}
${FRAME_INDEX_DECLARATIONS}
override DESCRIPTOR_WIDTH: u32;
`;

export const COMMIT_BODY = /* wgsl */ `
let slot = queryAction[queryActionOffset + 1u];
if (slot == MISSING_DATABASE_SLOT || complete[completeOffset] == 0u) { return; }
databaseDescriptors[databaseDescriptorsOffset + slot * DESCRIPTOR_WIDTH + index] =
  descriptor[descriptorOffset + index];
if (index == 0u) {
  let frameIndex = getFrameIndexHighLow();
  let row = frameIndicesOffset + slot * 2u;
  frameIndices[row] = frameIndex.y;
  frameIndices[row + 1u] = frameIndex.x;
  databaseState[databaseStateOffset] = min(databaseState[databaseStateOffset] + 1u, DATABASE_CAPACITY);
  databaseState[databaseStateOffset + 1u] = (slot + 1u) % DATABASE_CAPACITY;
  databaseState[databaseStateOffset + 2u] = frameIndex.y;
  databaseState[databaseStateOffset + 3u] = frameIndex.x;
  databaseState[databaseStateOffset + 4u] = parameters[parametersOffset + 2u];
}
`;
