// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_AXES_WGSL,
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS,
  OBJECT_BOX_YAW_MINIMUM as YAW_MINIMUM,
  OBJECT_BOX_YAW_MAXIMUM as YAW_MAXIMUM
} from '../object-boxes-3d/object-box-record';
import {
  GPU_OBJECT_BOX_TRANSFORM_FLAGS as TRANSFORM_FLAGS,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS,
  MAXIMUM_RIGIDITY_TOLERANCE,
  MINIMUM_RIGIDITY_TOLERANCE
} from './object-box-transform-parameters';

// Leaves room in f32 for the determinant and for summing translated centers times uint32 support.
export const OBJECT_BOX_TRANSFORM_MAXIMUM_COMPONENT = 2 ** 30;
// Direction norms below this are unresolved, including plane-projected headings from singular poses.
export const OBJECT_BOX_TRANSFORM_MINIMUM_DIRECTION_LENGTH = 1e-6;
// Eight float32 ulps at 1.0, covering rounding in the scaled products near collinearity.
export const OBJECT_BOX_TRANSFORM_MINIMUM_HEADING_SINE = 2 ** -20;

const RECORD_WGSL = /* wgsl */ `
const BOX_WORDS: u32 = ${BOX.strideWords}u;

fn readBoxVector(word: u32) -> vec3f {
  return vec3f(bitcast<f32>(boxes[word]), bitcast<f32>(boxes[word + 1u]), bitcast<f32>(boxes[word + 2u]));
}

fn writeBoxVector(word: u32, value: vec3f) {
  resultBoxes[word] = bitcast<u32>(value.x);
  resultBoxes[word + 1u] = bitcast<u32>(value.y);
  resultBoxes[word + 2u] = bitcast<u32>(value.z);
}

fn copyBox(sourceWord: u32, resultWord: u32) {
  for (var word = 0u; word < BOX_WORDS; word++) {
    resultBoxes[resultWord + word] = boxes[sourceWord + word];
  }
}
`;

export const OBJECT_BOX_TRANSFORM_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
${GUARDED_ATAN2_WGSL}
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('sourceToTarget', 'pose', 'loadBoxPose')}
${RECORD_WGSL}
${GPU_OBJECT_BOX_AXES_WGSL}
override POSE_COUNT: u32;
const POSE_WORDS: u32 = ${GPU_POSE_RECORD_LAYOUT.wordCount}u;
const MAXIMUM_COMPONENT: f32 = ${OBJECT_BOX_TRANSFORM_MAXIMUM_COMPONENT}.0;
const MINIMUM_DIRECTION_LENGTH: f32 = ${OBJECT_BOX_TRANSFORM_MINIMUM_DIRECTION_LENGTH};
const MINIMUM_DIRECTION_SQUARED: f32 = MINIMUM_DIRECTION_LENGTH * MINIMUM_DIRECTION_LENGTH;
const MINIMUM_HEADING_SINE: f32 = ${OBJECT_BOX_TRANSFORM_MINIMUM_HEADING_SINE};

fn isBoundedBoxVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z) &&
    all(abs(value) <= vec3f(MAXIMUM_COMPONENT));
}

fn gramError(gram: mat3x3f) -> f32 {
  let diagonal = abs(vec3f(gram[0].x, gram[1].y, gram[2].z) - vec3f(1.0));
  let offDiagonal = abs(vec3f(gram[0].y, gram[0].z, gram[1].z));
  let error = max(diagonal, offDiagonal);
  return max(error.x, max(error.y, error.z));
}

fn poseRigidityError(rotation: mat3x3f) -> f32 {
  let rotationTranspose = transpose(rotation);
  let rowError = gramError(rotation * rotationTranspose);
  let columnError = gramError(rotationTranspose * rotation);
  return max(abs(determinant(rotation) - 1.0), max(rowError, columnError));
}

fn largestDirectionComponent(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn withholdBoxGeometry(resultWord: u32) {
  writeBoxVector(resultWord + ${BOX.center}u, vec3f(getNaN()));
  resultBoxes[resultWord + ${BOX.yaw}u] = bitcast<u32>(getNaN());
}

fn withholdBoxFrame(resultWord: u32, flags: u32) {
  withholdBoxGeometry(resultWord);
  writeBoxVector(resultWord + ${BOX.up}u, vec3f(getNaN()));
  resultBoxes[resultWord + ${BOX.flags}u] = flags;
}

fn targetYaw(up: vec3f, heading: vec3f) -> f32 {
  let axes = getObjectBoxAxes(up, 0.0);
  var axisX = dot(heading, axes[0]);
  var axisY = dot(heading, axes[2]);
  // Heading is axial. Match the fitter's hemisphere and its tie at a perpendicular heading.
  if (axisX < 0.0 || (axisX == 0.0 && axisY > 0.0)) {
    axisX = -axisX;
    axisY = -axisY;
  }
  return clamp(guardedAtan2(axisY, axisX), ${YAW_MINIMUM}, ${YAW_MAXIMUM});
}
`;

export function getObjectBoxTransformBody(indexed: boolean): string {
  return /* wgsl */ `
let sourceWord = boxesOffset + index * BOX_WORDS;
let resultWord = resultBoxesOffset + index * BOX_WORDS;
copyBox(sourceWord, resultWord);
var flags = boxes[sourceWord + ${BOX.flags}u];
let tolerance = parameters[parametersOffset];
if (!isFiniteValue(tolerance) || tolerance < ${MINIMUM_RIGIDITY_TOLERANCE} || tolerance > ${MAXIMUM_RIGIDITY_TOLERANCE}) {
  withholdBoxFrame(resultWord, flags | ${BOX_FLAGS.invalidParameters}u);
  return;
}
let poseIndex = ${indexed ? 'poseIndices[poseIndicesOffset + index]' : '0u'};
if (poseIndex >= POSE_COUNT) {
  withholdBoxFrame(resultWord, flags | ${TRANSFORM_FLAGS.invalidPose}u);
  return;
}
let pose = loadBoxPose(sourceToTargetOffset + poseIndex * POSE_WORDS);
let rotation = poseRecordRotation(pose);
if (!isBoundedBoxVector(rotation[0]) || !isBoundedBoxVector(rotation[1]) ||
    !isBoundedBoxVector(rotation[2]) || !isBoundedBoxVector(poseRecordTranslation(pose))) {
  withholdBoxFrame(resultWord, flags | ${TRANSFORM_FLAGS.invalidPose}u);
  return;
}
if (poseRigidityError(rotation) > tolerance) {
  flags |= ${TRANSFORM_FLAGS.nonRigidTransform}u;
}
resultBoxes[resultWord + ${BOX.flags}u] = flags;

let boxStatus = boxes[sourceWord + ${BOX.status}u];
let usableBox = boxStatus == ${BOX_STATUS.ok}u || boxStatus == ${BOX_STATUS.partial}u;
let recordedUp = readBoxVector(sourceWord + ${BOX.up}u);
if (!isBoundedBoxVector(recordedUp) || dot(recordedUp, recordedUp) < MINIMUM_DIRECTION_SQUARED) {
  if (usableBox) { withholdBoxFrame(resultWord, flags | ${BOX_FLAGS.uncertifiedGeometry}u); }
  return;
}
let sourceUp = getObjectBoxUnitUp(recordedUp);
let rotatedUp = rotation * sourceUp;
if (dot(rotatedUp, rotatedUp) < MINIMUM_DIRECTION_SQUARED) {
  withholdBoxFrame(resultWord, flags | ${TRANSFORM_FLAGS.invalidPose}u);
  return;
}
let transformedUp = normalize(rotatedUp);
writeBoxVector(resultWord + ${BOX.up}u, transformedUp);
if (!usableBox) { return; }

let center = readBoxVector(sourceWord + ${BOX.center}u);
let size = readBoxVector(sourceWord + ${BOX.size}u);
let yaw = bitcast<f32>(boxes[sourceWord + ${BOX.yaw}u]);
if (!isBoundedBoxVector(center) || !isBoundedBoxVector(size) || any(size <= vec3f(0.0)) ||
    !isFiniteValue(yaw) || yaw < ${YAW_MINIMUM} || yaw > ${YAW_MAXIMUM} ||
    !hasUsableObjectBoxYawSeed(recordedUp)) {
  withholdBoxGeometry(resultWord);
  resultBoxes[resultWord + ${BOX.flags}u] = flags | ${BOX_FLAGS.uncertifiedGeometry}u;
  return;
}
let rotatedHeading = rotation * getObjectBoxAxes(recordedUp, yaw)[0];
// Test the original directions with component scaling before any unit-vector projection.
let headingScale = max(largestDirectionComponent(rotatedHeading), MINIMUM_DIRECTION_LENGTH);
let scaledHeading = rotatedHeading / headingScale;
let scaledUp = rotatedUp / largestDirectionComponent(rotatedUp);
let headingCross = cross(scaledUp, scaledHeading);
let crossLength = length(headingCross);
let scaledUpLength = length(scaledUp);
if (crossLength <= MINIMUM_HEADING_SINE * scaledUpLength * length(scaledHeading) ||
    headingScale * crossLength < MINIMUM_DIRECTION_LENGTH * scaledUpLength) {
  withholdBoxGeometry(resultWord);
  resultBoxes[resultWord + ${BOX.flags}u] = flags | ${TRANSFORM_FLAGS.invalidPose}u;
  return;
}
let projectedHeading = cross(headingCross, scaledUp);
writeBoxVector(resultWord + ${BOX.center}u, applyPoseRecord(pose, center));
resultBoxes[resultWord + ${BOX.yaw}u] = bitcast<u32>(targetYaw(transformedUp, projectedHeading));
`;
}

const MERGE_CAPACITY_WGSL = /* wgsl */ `
const MAXIMUM_MERGE_OBJECTS: u32 = ${GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS}u;
`;

export const OBJECT_BOX_TRANSFORM_LEADER_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${MERGE_CAPACITY_WGSL}
const BOX_WORDS: u32 = ${BOX.strideWords}u;

fn usableMergeId(word: u32) -> u32 {
  let status = boxes[word + ${BOX.status}u];
  let usableStatus = status == ${BOX_STATUS.ok}u || status == ${BOX_STATUS.partial}u;
  // Every failed transform of an otherwise usable box writes NaN to all center components.
  let usableCenter = isFiniteValueBits(boxes[word + ${BOX.center}u]);
  return select(${GPU_BACKGROUND_LABEL}u, boxes[word + ${BOX.objectId}u], usableStatus && usableCenter);
}
`;

export const OBJECT_BOX_TRANSFORM_LEADER_BODY = /* wgsl */ `
let boxWord = boxesOffset + index * BOX_WORDS;
let objectId = usableMergeId(boxWord);
var leader = index;
if (objectId != ${GPU_BACKGROUND_LABEL}u) {
  for (var candidate = 0u; candidate < MAXIMUM_MERGE_OBJECTS; candidate++) {
    if (candidate >= index) { break; }
    if (usableMergeId(boxesOffset + candidate * BOX_WORDS) == objectId) {
      leader = candidate;
      break;
    }
  }
}
leaders[leadersOffset + index] = leader;
keepRows[keepRowsOffset + index] = u32(leader == index);
`;

// Transformed coordinates are below 2^62, total support is below 2^40,
// and the fixed-point unit for a binary32 coordinate is 2^-149.
const MERGED_CENTER_WORDS = 8;

export const OBJECT_BOX_TRANSFORM_MERGE_DECLARATIONS = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(MERGED_CENTER_WORDS)}
${IS_FINITE_VALUE_BITS_WGSL}
${RECORD_WGSL}
${GPU_OBJECT_BOX_AXES_WGSL}
${MERGE_CAPACITY_WGSL}
override OBJECT_COUNT: u32;
override OUTPUT_CAPACITY: u32;

fn getBoxAxes(boxWord: u32) -> mat3x3f {
  let recordedUp = readBoxVector(boxWord + ${BOX.up}u);
  let yaw = bitcast<f32>(boxes[boxWord + ${BOX.yaw}u]);
  return getObjectBoxAxes(recordedUp, yaw);
}
fn getRoundedMergeCenter(leader: u32, axis: u32, weighted: bool) -> f32 {
  var numerator: array<u32, ${MERGED_CENTER_WORDS}>;
  var denominator = vec2u(0u);
  for (var member = leader; member < MAXIMUM_MERGE_OBJECTS && member < OBJECT_COUNT; member++) {
    if (leaders[leadersOffset + member] != leader) { continue; }
    let word = boxesOffset + member * BOX_WORDS;
    let bits = boxes[word + ${BOX.center}u + axis];
    let weight = select(1u, boxes[word + ${BOX.supportPixelCount}u], weighted);
    if (weight == 0u) { continue; }
    let product = multiplyUint32Wide(getExactFloat32Significand(bits), weight);
    addExactShiftedMagnitude(&numerator, vec3u(product.y, product.x, 0u),
      getExactFloat32Shift(bits), (bits & 0x80000000u) != 0u);
    denominator = addUint64(denominator, vec2u(0u, weight));
  }

  let sign = numerator[${MERGED_CENTER_WORDS - 1}u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var word = 0u; word < ${MERGED_CENTER_WORDS}u; word++) {
      let inverted = ~numerator[word];
      let magnitude = inverted + carry;
      numerator[word] = magnitude;
      carry = u32(magnitude < inverted);
    }
  }

  // Divide in units of the smallest binary32 subnormal. Retain the leading 24
  // quotient bits plus the guard and sticky evidence for nearest-even rounding.
  var remainder = vec2u(0u);
  var topBit = -1;
  var significand = 0u;
  var guard = false;
  var sticky = false;
  for (var remaining = ${MERGED_CENTER_WORDS * 32}u; remaining > 0u; remaining--) {
    let bit = remaining - 1u;
    let incoming = (numerator[bit >> 5u] >> (bit & 31u)) & 1u;
    if (incoming == 0u && all(remainder == vec2u(0u)) && topBit < 0) { continue; }
    remainder = vec2u((remainder.x << 1u) | (remainder.y >> 31u),
      (remainder.y << 1u) | incoming);
    let quotientBit = compareUint64(remainder, denominator) >= 0;
    if (quotientBit) {
      remainder = subtractUint64(remainder, denominator);
      if (topBit < 0) { topBit = i32(bit); }
    }
    if (topBit < 0) { continue; }
    let offset = topBit - i32(bit);
    if (offset < 24) {
      significand = (significand << 1u) | u32(quotientBit);
    } else if (offset == 24) {
      guard = quotientBit;
    } else {
      sticky = sticky || quotientBit;
    }
  }

  sticky = sticky || any(remainder != vec2u(0u));
  if (topBit < 24) {
    // When the whole integer quotient fits, its fractional remainder sets the
    // guard. This also handles rounding to zero and crossing the normal boundary.
    let midpoint = compareUint64(addUint64(remainder, remainder), denominator);
    guard = midpoint >= 0;
    sticky = midpoint > 0;
  }
  let roundUp = guard && (sticky || (significand & 1u) != 0u);
  let encoding = (u32(max(topBit - 23, 0)) << 23u) + significand + u32(roundUp);
  return bitcast<f32>(sign | encoding);
}

`;

export const OBJECT_BOX_TRANSFORM_MERGE_BODY = /* wgsl */ `
let evidenceWord = approximationRowsOffset + index;
approximationRows[evidenceWord] = 0u;
let destination = offsets[offsetsOffset + index];
if (destination >= OUTPUT_CAPACITY || leaders[leadersOffset + index] != index) { return; }
let firstWord = boxesOffset + index * BOX_WORDS;
let resultWord = resultBoxesOffset + destination * BOX_WORDS;
copyBox(firstWord, resultWord);
sourceRows[sourceRowsOffset + destination] = index;

var axes: mat3x3f;
var origin = vec3f(0.0);
var lower = vec3f(0.0);
var upper = vec3f(0.0);
var memberCount = 1u;
var support = boxes[firstWord + ${BOX.supportPixelCount}u];
var status = boxes[firstWord + ${BOX.status}u];
var flags = boxes[firstWord + ${BOX.flags}u];
for (var member = index + 1u; member < MAXIMUM_MERGE_OBJECTS; member++) {
  if (member >= OBJECT_COUNT) { break; }
  if (leaders[leadersOffset + member] != index) { continue; }
  if (memberCount == 1u) {
    // The first match certifies that both records have usable, transformed geometry.
    axes = getBoxAxes(firstWord);
    origin = readBoxVector(firstWord + ${BOX.center}u);
    upper = 0.5 * readBoxVector(firstWord + ${BOX.size}u);
    lower = -upper;
  }
  let memberWord = boxesOffset + member * BOX_WORDS;
  let memberCenter = readBoxVector(memberWord + ${BOX.center}u);
  let delta = memberCenter - origin;
  let memberSupport = boxes[memberWord + ${BOX.supportPixelCount}u];
  memberCount++;
  if (memberSupport > 0xffffffffu - support) { flags |= ${TRANSFORM_FLAGS.supportCountSaturated}u; }
  support += min(memberSupport, 0xffffffffu - support);
  status = max(status, boxes[memberWord + ${BOX.status}u]);
  // Only the representative supplies the output up vector and its v1 provenance.
  flags |= boxes[memberWord + ${BOX.flags}u] & ~${BOX_FLAGS.approximation}u;

  let halfSize = 0.5 * readBoxVector(memberWord + ${BOX.size}u);
  let memberInSharedAxes = transpose(axes) * getBoxAxes(memberWord);
  let radius = abs(memberInSharedAxes[0]) * halfSize.x +
    abs(memberInSharedAxes[1]) * halfSize.y + abs(memberInSharedAxes[2]) * halfSize.z;
  let projectedCenter = transpose(axes) * delta;
  lower = min(lower, projectedCenter - radius);
  upper = max(upper, projectedCenter + radius);
}
if (memberCount == 1u) {
  let upWord = firstWord + ${BOX.up}u;
  let approximateUp = (flags & ${BOX_FLAGS.approximation}u) != 0u &&
    isFiniteValueBits(boxes[upWord]) && isFiniteValueBits(boxes[upWord + 1u]) &&
    isFiniteValueBits(boxes[upWord + 2u]);
  let approximateBox = (flags & ${TRANSFORM_FLAGS.nonRigidTransform | TRANSFORM_FLAGS.mergedApproximation}u) != 0u &&
    (status == ${BOX_STATUS.ok}u || status == ${BOX_STATUS.partial}u) &&
    isFiniteValueBits(boxes[firstWord + ${BOX.center}u]);
  approximationRows[evidenceWord] = u32(approximateUp || approximateBox);
  return;
}
let weighted = support > 0u;
let publishedCenter = vec3f(
  getRoundedMergeCenter(index, 0u, weighted),
  getRoundedMergeCenter(index, 1u, weighted),
  getRoundedMergeCenter(index, 2u, weighted));
let relativeCenter = transpose(axes) * (publishedCenter - origin);
writeBoxVector(resultWord + ${BOX.center}u, publishedCenter);
writeBoxVector(resultWord + ${BOX.size}u, 2.0 * max(relativeCenter - lower, upper - relativeCenter));
resultBoxes[resultWord + ${BOX.supportPixelCount}u] = support;
resultBoxes[resultWord + ${BOX.status}u] = status;
resultBoxes[resultWord + ${BOX.flags}u] = flags | ${TRANSFORM_FLAGS.mergedApproximation}u;
approximationRows[evidenceWord] = 1u;
`;
