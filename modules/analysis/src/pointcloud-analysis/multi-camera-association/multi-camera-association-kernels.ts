// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_BACKGROUND_LABEL,
  GPU_CAMERA_AVAILABILITY,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE
} from '../../analysis-core/contracts/camera-geometry';
import {DENSE_SOLVE_STATUS_WGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../object-boxes-3d/object-box-record';
import {
  GPU_MULTI_CAMERA_CALIBRATION_LAYOUT as CALIBRATION,
  GPU_MULTI_CAMERA_DETECTION_LAYOUT as DETECTION,
  TRACK_STATE_FRAME_HIGH,
  TRACK_STATE_FRAME_LOW,
  TRACK_STATE_STAMP_PRESENT
} from './multi-camera-association-layout';
import {
  GPU_MULTI_CAMERA_PARAMETER_LAYOUT as PARAMETERS,
  MAXIMUM_DLT_SWEEPS,
  MAXIMUM_MISSED_FRAMES
} from './multi-camera-association-parameters';

export const ASSOCIATION_DECLARATIONS = /* wgsl */ `
const MISSING = ${GPU_BACKGROUND_LABEL}u;
const CAMERA_AVAILABLE = ${GPU_CAMERA_AVAILABILITY.available}u;
const CAMERA_UNAVAILABLE = ${GPU_CAMERA_AVAILABILITY.unavailable}u;
const DLT_EXHAUSTED = 0xfffffffdu;
const UNINFORMATIVE_PAIR = 0xfffffffeu;
const HAS_RAY = 1u;
const HAS_POINT = 2u;
const HAS_EMBEDDING = 4u;
const MALFORMED = 8u;
const BOX_CANDIDATE_OVERFLOW = 16u;
const BOX_INPUT_INCOMPLETE = 32u;
const GEOMETRY = HAS_RAY | HAS_POINT;
const MISSING_FLOAT = 0x7fc00000u;
const COORDINATE_LIMIT = 100000.0;

${IS_FINITE_VALUE_WGSL}
fn inRange(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}

fn maxMagnitude(point: vec3<f32>) -> f32 {
  return max(abs(point.x), max(abs(point.y), abs(point.z)));
}

fn boundedPoint(point: vec3<f32>) -> bool {
  return inRange(point.x, -COORDINATE_LIMIT, COORDINATE_LIMIT) &&
    inRange(point.y, -COORDINATE_LIMIT, COORDINATE_LIMIT) &&
    inRange(point.z, -COORDINATE_LIMIT, COORDINATE_LIMIT);
}

`;

export const PARAMETER_DECLARATIONS = /* wgsl */ `
fn parameter(word: u32) -> f32 {
  return bitcast<f32>(settings[settingsOffset + word]);
}

fn parametersValid() -> bool {
  return inRange(parameter(0u), 0.0001, 100000.0) &&
    inRange(parameter(1u), 0.001, 10000.0) &&
    inRange(parameter(2u), -1.0, 1.0) &&
    inRange(parameter(3u), 0.0, 16.0) &&
    inRange(parameter(4u), 0.0, 1.0) &&
    inRange(parameter(5u), 0.0, 100000.0) &&
    settings[settingsOffset + 6u] <= ${MAXIMUM_MISSED_FRAMES}u &&
    settings[settingsOffset + 7u] <= 1u && frameGap() != 0u;
}

fn frameGap() -> u32 {
  return settings[settingsOffset + ${PARAMETERS.frameGap}u];
}

fn maximumMissedFrames() -> u32 {
  return settings[settingsOffset + ${PARAMETERS.maximumMissedFrames}u];
}

fn classCompatible(leftClass: u32, rightClass: u32) -> bool {
  return leftClass == MISSING || rightClass == MISSING || leftClass == rightClass;
}

fn appearanceCost(cosine: f32) -> f32 {
  if (cosine < parameter(2u)) { return -1.0; }
  return parameter(3u) * (1.0 - cosine) * 0.5;
}
`;

export const CAMERA_DECLARATIONS = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
${getGPUCameraRecordLoadWGSL('calibration', 'pose', 'loadCameraPose')}
${getGPUCameraRecordLoadWGSL('calibration', 'pinhole', 'loadCameraIntrinsics')}

struct RigCamera {
  cameraToOutput: mat3x3<f32>,
  origin: vec3<f32>,
  intrinsics: array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>,
}

fn readCamera(cameraIndex: u32) -> RigCamera {
  let start = calibrationOffset + cameraIndex * CALIBRATION_STRIDE;
  let pose = loadCameraPose(start);
  return RigCamera(poseRecordRotation(pose), poseRecordTranslation(pose),
    loadCameraIntrinsics(start + ${CALIBRATION.intrinsics}u));
}

fn cameraGramError(gram: mat3x3<f32>) -> f32 {
  return max(
    maxMagnitude(gram[0] - vec3<f32>(1.0, 0.0, 0.0)),
    max(maxMagnitude(gram[1] - vec3<f32>(0.0, 1.0, 0.0)),
        maxMagnitude(gram[2] - vec3<f32>(0.0, 0.0, 1.0)))
  );
}

fn validCamera(camera: RigCamera) -> bool {
  if (!boundedPoint(camera.origin) ||
      !inRange(camera.intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.fx}], 0.001, 1000000.0) ||
      !inRange(camera.intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.fy}], 0.001, 1000000.0) ||
      !inRange(camera.intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.cx}], -100000.0, 100000.0) ||
      !inRange(camera.intrinsics[${GPU_PINHOLE_RECORD_LAYOUT.cy}], -100000.0, 100000.0)) {
    return false;
  }
  let rotation = camera.cameraToOutput;
  if (!boundedPoint(rotation[0]) || !boundedPoint(rotation[1]) || !boundedPoint(rotation[2])) {
    return false;
  }
  let rotationTranspose = transpose(rotation);
  let error = max(cameraGramError(rotationTranspose * rotation), cameraGramError(rotation * rotationTranspose));
  return max(error, abs(determinant(rotation) - 1.0)) <= ${GPU_POSE_RIGIDITY_TOLERANCE};
}

fn cameraPoint(camera: RigCamera, point: vec3<f32>) -> vec3<f32> {
  return transpose(camera.cameraToOutput) * (point - camera.origin);
}

fn project(camera: RigCamera, localPoint: vec3<f32>) -> vec2<f32> {
  return projectPinhole(localPoint, camera.intrinsics);
}

fn inImage(pixel: vec2<f32>, size: vec2<f32>) -> bool {
  return all(pixel >= vec2<f32>(-0.5)) && all(pixel < size - vec2<f32>(0.5));
}
`;

export function getCameraValidityWGSL(hasView: boolean, hasInlineAvailability: boolean): string {
  const body = hasView
    ? 'return cameraValidity[cameraValidityOffset + cameraIndex];'
    : hasInlineAvailability
      ? `let word = calibration[calibrationOffset + cameraIndex * CALIBRATION_STRIDE + ${CALIBRATION.availability}u];
  return select(select(MISSING, CAMERA_AVAILABLE, word == f32(CAMERA_AVAILABLE)),
    CAMERA_UNAVAILABLE, word == f32(CAMERA_UNAVAILABLE));`
      : 'return CAMERA_AVAILABLE;';
  return /* wgsl */ `
fn readCameraValidity(cameraIndex: u32) -> u32 {
  ${body}
}
`;
}

export const CAMERA_REPROJECTION_DECLARATIONS = /* wgsl */ `
fn pixelResidualCost(camera: RigCamera, localPoint: vec3<f32>, pixel: vec2<f32>) -> f32 {
  if (localPoint.z <= 0.00001) { return -1.0; }
  let residual = project(camera, localPoint) - pixel;
  let bound = parameter(1u);
  if (!inRange(residual.x, -bound, bound) || !inRange(residual.y, -bound, bound)) {
    return -1.0;
  }
  let cost = length(residual / bound);
  return select(-1.0, cost, cost <= 1.0);
}
`;

export function getNormalizeObservationBody(
  cameraIndex: number,
  firstRow: number,
  width: number,
  height: number,
  detections: boolean,
  objectBoxes: boolean,
  embeddings: boolean
): string {
  return /* wgsl */ `
let row = index + ${firstRow}u;
let destination = observationsOffset + row * OBSERVATION_WORDS;
let camera = readCamera(${cameraIndex}u);
var flags = 0u;
var classId = MISSING;
var score = 0.0;
var pixel = vec2<f32>(0.0);
var point = vec3<f32>(0.0);
if (readCameraValidity(${cameraIndex}u) == CAMERA_AVAILABLE && parametersValid() && validCamera(camera)) {
  ${
    detections
      ? /* wgsl */ `
  let detectionStart = detectionsOffset + index * ${DETECTION.strideWords}u;
  if (detections[detectionStart + ${DETECTION.mask}u] != 0u) {
    let reportedScore = bitcast<f32>(detections[detectionStart + ${DETECTION.score}u]);
    let lower = vec2<f32>(bitcast<f32>(detections[detectionStart + ${DETECTION.box}u]),
                          bitcast<f32>(detections[detectionStart + ${DETECTION.box + 1}u]));
    let upper = vec2<f32>(bitcast<f32>(detections[detectionStart + ${DETECTION.box + 2}u]),
                          bitcast<f32>(detections[detectionStart + ${DETECTION.box + 3}u]));
    pixel = 0.5 * lower + 0.5 * upper;
    if (detections[detectionStart + ${DETECTION.useInteriorPoint}u] != 0u) {
      pixel = vec2<f32>(bitcast<f32>(detections[detectionStart + ${DETECTION.interiorPoint}u]),
                        bitcast<f32>(detections[detectionStart + ${DETECTION.interiorPoint + 1}u]));
    }
    if (!inRange(reportedScore, 0.0, 1.0) ||
        !boundedPoint(vec3<f32>(lower, 0.0)) || !boundedPoint(vec3<f32>(upper, 0.0)) ||
        !boundedPoint(vec3<f32>(pixel, 0.0)) || !all(lower < upper) ||
        !all(pixel >= lower) || !all(pixel <= upper) ||
        !inImage(pixel, vec2<f32>(${width}.0, ${height}.0))) {
      flags |= MALFORMED;
    } else if (reportedScore >= parameter(4u)) {
      score = reportedScore;
      classId = detections[detectionStart + ${DETECTION.classId}u];
      flags |= HAS_RAY;
    }
  }`
      : ''
  }
  ${
    objectBoxes
      ? /* wgsl */ `
  let boxStart = boxesOffset + index * ${BOX.strideWords}u;
  let boxStatus = boxes[boxStart + ${BOX.status}u];
  let boxEvidence = boxes[boxStart + ${BOX.flags}u];
  let support = boxes[boxStart + ${BOX.supportPixelCount}u];
  if ((boxEvidence & ${BOX_FLAGS.candidateOverflow}u) != 0u) { flags |= BOX_CANDIDATE_OVERFLOW; }
  let occupied = support > 0u || (boxEvidence & ${BOX_FLAGS.invalidFractionExceeded}u) != 0u;
  let failed = boxStatus == ${BOX_STATUS.tooFewPoints}u || boxStatus == ${BOX_STATUS.degenerate}u;
  if ((boxEvidence & ${BOX_FLAGS.invalidParameters | BOX_FLAGS.uncertifiedGeometry}u) != 0u ||
      (occupied && (failed || (boxEvidence & ${BOX_FLAGS.upUnavailable}u) != 0u))) {
    flags |= BOX_INPUT_INCOMPLETE;
  }
  if (boxStatus <= ${BOX_STATUS.partial}u && (flags & (BOX_CANDIDATE_OVERFLOW | BOX_INPUT_INCOMPLETE)) == 0u) {
    let confidence = bitcast<f32>(boxes[boxStart + ${BOX.confidence}u]);
    if (!inRange(confidence, 0.0, 1.0)) {
      flags |= MALFORMED;
    } else if (confidence > 0.0 && confidence >= parameter(4u)) {
      let localPoint = vec3<f32>(
        bitcast<f32>(boxes[boxStart + ${BOX.center}u]),
        bitcast<f32>(boxes[boxStart + ${BOX.center + 1}u]),
        bitcast<f32>(boxes[boxStart + ${BOX.center + 2}u])
      );
      let boxClass = boxes[boxStart + ${BOX.classId}u];
      if (!boundedPoint(localPoint) || localPoint.z <= 0.0 || !classCompatible(classId, boxClass)) {
        flags |= MALFORMED;
      } else {
        point = camera.cameraToOutput * localPoint + camera.origin;
        // Gate the supplied centre in its native camera frame before admitting metric evidence.
        let conflicts = (flags & HAS_RAY) != 0u &&
          pixelResidualCost(camera, localPoint, pixel) < 0.0;
        if (boundedPoint(point) && !conflicts) {
          flags |= HAS_POINT;
          if (classId == MISSING) { classId = boxClass; }
          score = max(score, confidence);
        } else {
          flags |= MALFORMED;
        }
      }
    }
  } else if (boxStatus > ${BOX_STATUS.degenerate}u) {
    flags |= MALFORMED;
  }`
      : ''
  }
  ${
    embeddings
      ? /* wgsl */ `
  if ((flags & GEOMETRY) != 0u) {
    let source = descriptorsOffset + index * EMBEDDING_DIMENSION;
    let descriptorDestination = featuresOffset + row * EMBEDDING_DIMENSION;
    var scale = 0.0;
    var finite = true;
    for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
      let value = descriptors[source + component];
      if (!isFiniteValue(value)) {
        finite = false;
        break;
      }
      scale = max(scale, abs(value));
    }
    if (!finite) {
      flags |= MALFORMED;
    } else if (scale >= 1.17549435e-38) {
      var normSquared = 0.0;
      for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
        let scaled = descriptors[source + component] / scale;
        normSquared += scaled * scaled;
      }
      let inverseNorm = inverseSqrt(normSquared);
      for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
        features[descriptorDestination + component] = (descriptors[source + component] / scale) * inverseNorm;
      }
      flags |= HAS_EMBEDDING;
    }
  }`
      : ''
  }
}
observations[destination] = ${cameraIndex}u;
observations[destination + 1u] = flags;
observations[destination + 2u] = classId;
observations[destination + 3u] = bitcast<u32>(score);
observations[destination + 4u] = bitcast<u32>(pixel.x);
observations[destination + 5u] = bitcast<u32>(pixel.y);
observations[destination + 6u] = bitcast<u32>(point.x);
observations[destination + 7u] = bitcast<u32>(point.y);
observations[destination + 8u] = bitcast<u32>(point.z);
`;
}

export const OBSERVATION_DECLARATIONS = /* wgsl */ `
struct Observation {
  cameraIndex: u32,
  flags: u32,
  classId: u32,
  score: f32,
  pixel: vec2<f32>,
  point: vec3<f32>,
}

fn readObservation(row: u32) -> Observation {
  let start = observationsOffset + row * OBSERVATION_WORDS;
  return Observation(
    observations[start], observations[start + 1u], observations[start + 2u],
    bitcast<f32>(observations[start + 3u]),
    vec2<f32>(bitcast<f32>(observations[start + 4u]), bitcast<f32>(observations[start + 5u])),
    vec3<f32>(bitcast<f32>(observations[start + 6u]), bitcast<f32>(observations[start + 7u]),
              bitcast<f32>(observations[start + 8u]))
  );
}

fn reprojectionCost(observation: Observation, point: vec3<f32>) -> f32 {
  let camera = readCamera(observation.cameraIndex);
  return pixelResidualCost(camera, cameraPoint(camera, point), observation.pixel);
}

fn membersDistanceCost(leftPoint: vec3<f32>, rightPoint: vec3<f32>) -> f32 {
  let cost = distance(leftPoint, rightPoint) / parameter(0u);
  return select(-1.0, cost, cost <= 1.0);
}
`;

// The shared solver reads the ten lower-triangle entries at row-major stride four.
const ACCUMULATE_DLT_GRAM_WGSL = ['x', 'y', 'z', 'w']
  .flatMap((rowAxis, row) =>
    ['x', 'y', 'z', 'w'].slice(0, row + 1).map(
      (columnAxis, column) =>
        `entries[${row * 4 + column}] += horizontal.${rowAxis} * horizontal.${columnAxis} +
      vertical.${rowAxis} * vertical.${columnAxis};`
    )
  )
  .join('\n    ');

export const FIT_DECLARATIONS = /* wgsl */ `
${DENSE_SOLVE_STATUS_WGSL}
${getSymmetricEigenWGSL(4)}

const FIT_REJECTED = 0u;
const FIT_VALID = 1u;
const FIT_EXHAUSTED = 2u;
const FIT_UNINFORMATIVE = 3u;

struct CenterFit {
  point: vec3<f32>,
  cost: f32,
  code: u32,
}

fn triangulateMembers(members: array<u32, CAMERA_COUNT>, origin: vec3<f32>, normalizationScale: f32) -> CenterFit {
  // A shared local origin and scale normalize every camera translation in the same frame.
  var entries: array<f32, 16>;
  for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
    let member = members[cameraIndex];
    if (member == MISSING) { continue; }
    let observation = readObservation(member);
    let camera = readCamera(cameraIndex);
    let normalizedPixel = unprojectPinhole(observation.pixel, 1.0, camera.intrinsics).xy;
    let translation = transpose(camera.cameraToOutput) * ((origin - camera.origin) / normalizationScale);
    let depthRow = vec4<f32>(camera.cameraToOutput[2], translation.z);
    let horizontal = normalizedPixel.x * depthRow - vec4<f32>(camera.cameraToOutput[0], translation.x);
    let vertical = normalizedPixel.y * depthRow - vec4<f32>(camera.cameraToOutput[1], translation.y);
    ${ACCUMULATE_DLT_GRAM_WGSL}
  }
  var vectors: array<f32, 16>;
  let decomposition = getSymmetricEigen_4(&entries, &vectors, 4u, ${MAXIMUM_DLT_SWEEPS}u, 0.000001);
  if (decomposition.status == DENSE_SOLVE_NOT_CONVERGED) {
    return CenterFit(vec3<f32>(0.0), 0.0, FIT_EXHAUSTED);
  }
  if (decomposition.status != DENSE_SOLVE_OK || decomposition.values[3] <= 0.0) {
    return CenterFit(vec3<f32>(0.0), 0.0, FIT_REJECTED);
  }
  let homogeneous = vec4<f32>(vectors[0], vectors[4], vectors[8], vectors[12]);
  if (decomposition.values[1] - max(0.0, decomposition.values[0]) <= 0.000001 * decomposition.values[3] ||
      abs(homogeneous.w) <= 0.00001) {
    return CenterFit(vec3<f32>(0.0), 0.0, FIT_UNINFORMATIVE);
  }
  return CenterFit(origin + normalizationScale * (homogeneous.xyz / homogeneous.w), 0.0, FIT_VALID);
}

fn fitMembers(members: array<u32, CAMERA_COUNT>) -> CenterFit {
  var total = vec3<f32>(0.0);
  var metricCount = 0u;
  var rayCount = 0u;
  var origin = vec3<f32>(0.0);
  var baseline = 0.0;
  var normalizationScale = 0.0;
  var rayOrigins: array<vec3<f32>, CAMERA_COUNT>;
  for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
    let member = members[cameraIndex];
    if (member == MISSING) { continue; }
    let observation = readObservation(member);
    if ((observation.flags & HAS_POINT) != 0u) {
      total += observation.point;
      metricCount++;
    }
    if ((observation.flags & HAS_RAY) != 0u) {
      let camera = readCamera(cameraIndex);
      if (rayCount == 0u) { origin = camera.origin; }
      for (var previousRay = 0u; previousRay < rayCount; previousRay++) {
        baseline = max(baseline, length(camera.origin - rayOrigins[previousRay]));
      }
      normalizationScale = max(normalizationScale, maxMagnitude(camera.origin - origin));
      rayOrigins[rayCount] = camera.origin;
      rayCount++;
    }
  }

  let rejected = CenterFit(vec3<f32>(0.0), 0.0, FIT_REJECTED);
  var fit = rejected;
  if (metricCount > 0u) {
    fit = CenterFit(total / f32(metricCount), 0.0, FIT_VALID);
  } else if (rayCount >= 2u) {
    if (baseline < 0.00001) {
      return CenterFit(vec3<f32>(0.0), 0.0, FIT_UNINFORMATIVE);
    }
    fit = triangulateMembers(members, origin, normalizationScale);
  }
  if (fit.code != FIT_VALID) { return fit; }
  if (!boundedPoint(fit.point)) { return rejected; }

  for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
    let member = members[cameraIndex];
    if (member == MISSING) { continue; }
    let observation = readObservation(member);
    if ((observation.flags & HAS_POINT) != 0u) {
      let cost = membersDistanceCost(observation.point, fit.point);
      if (cost < 0.0) { return rejected; }
      fit.cost = max(fit.cost, cost);
    }
    if ((observation.flags & HAS_RAY) != 0u) {
      let cost = reprojectionCost(observation, fit.point);
      if (cost < 0.0) { return rejected; }
      fit.cost = max(fit.cost, cost);
    }
  }
  return fit;
}
`;

export const PAIR_BODY = /* wgsl */ `
edgeRows[edgeRowsOffset + index] = index;
edgeCosts[edgeCostsOffset + index] = MISSING;
let leftRow = index / DETECTION_COUNT;
let rightRow = index % DETECTION_COUNT;
if (leftRow >= rightRow) { return; }
let left = readObservation(leftRow);
let right = readObservation(rightRow);
if (left.cameraIndex == right.cameraIndex || (left.flags & GEOMETRY) == 0u ||
    (right.flags & GEOMETRY) == 0u || !classCompatible(left.classId, right.classId)) { return; }

var distanceCost = 0.0;
if ((left.flags & HAS_POINT) != 0u && (right.flags & HAS_POINT) != 0u) {
  distanceCost = membersDistanceCost(left.point, right.point);
  if (distanceCost < 0.0) { return; }
}
var descriptorCost = 0.0;
if ((left.flags & right.flags & HAS_EMBEDDING) != 0u) {
  var cosine = 0.0;
  for (var component = 0u; component < EMBEDDING_DIMENSION; component++) {
    cosine += features[featuresOffset + leftRow * EMBEDDING_DIMENSION + component] *
              features[featuresOffset + rightRow * EMBEDDING_DIMENSION + component];
  }
  descriptorCost = appearanceCost(clamp(cosine, -1.0, 1.0));
  if (descriptorCost < 0.0) { return; }
}

var members: array<u32, CAMERA_COUNT>;
for (var cameraIndex = 0u; cameraIndex < CAMERA_COUNT; cameraIndex++) {
  members[cameraIndex] = MISSING;
}
members[left.cameraIndex] = leftRow;
members[right.cameraIndex] = rightRow;
let fit = fitMembers(members);
if (fit.code == FIT_EXHAUSTED) { edgeCosts[edgeCostsOffset + index] = DLT_EXHAUSTED; }
if (fit.code == FIT_UNINFORMATIVE) { edgeCosts[edgeCostsOffset + index] = UNINFORMATIVE_PAIR; }
if (fit.code == FIT_VALID) {
  edgeCosts[edgeCostsOffset + index] = bitcast<u32>(max(distanceCost, fit.cost) + descriptorCost);
}
`;

export const PACK_CAMERA_BODY = /* wgsl */ `
let destination = calibrationOutOffset + index * CALIBRATION_STRIDE;
for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
  calibrationOut[destination + word] = cameraPoses[cameraPosesOffset + index * ${GPU_POSE_RECORD_LAYOUT.wordCount}u + word];
}
for (var word = 0u; word < ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u; word++) {
  calibrationOut[destination + ${CALIBRATION.intrinsics}u + word] =
    pinhole[pinholeOffset + index * ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u + word];
}
`;

export const UNPACK_POSES_BODY = /* wgsl */ `
for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
  cameraPoses[cameraPosesOffset + index * ${GPU_POSE_RECORD_LAYOUT.wordCount}u + word] =
    calibration[calibrationOffset + index * CALIBRATION_STRIDE + word];
}
`;

export const RESOLVE_FRAME_GAP_BODY = /* wgsl */ `
${Array.from(
  {length: PARAMETERS.wordCount},
  (_, word) =>
    `resolvedSettings[resolvedSettingsOffset + ${word}u] = settings[settingsOffset + ${word}u];`
).join('\n')}
let gapWord = resolvedSettingsOffset + ${PARAMETERS.frameGap}u;
resolvedSettings[gapWord] = 0u;
if (!parametersValid()) { return; }

let currentLow = frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexLow}u];
let currentHigh = frameStamp[frameStampOffset + ${GPU_FRAME_STAMP_LAYOUT.frameIndexHigh}u];
var gap = 1u;
if (state[stateOffset + ${TRACK_STATE_STAMP_PRESENT}u] != 0u &&
    settings[settingsOffset + ${PARAMETERS.reset}u] == 0u) {
  let previousLow = state[stateOffset + ${TRACK_STATE_FRAME_LOW}u];
  let previousHigh = state[stateOffset + ${TRACK_STATE_FRAME_HIGH}u];
  if (currentHigh < previousHigh || (currentHigh == previousHigh && currentLow <= previousLow)) {
    return;
  }
  let borrow = u32(currentLow < previousLow);
  let highDifference = currentHigh - previousHigh - borrow;
  gap = select(currentLow - previousLow, MISSING, highDifference != 0u);
}
resolvedSettings[gapWord] = gap;
state[stateOffset + ${TRACK_STATE_STAMP_PRESENT}u] = 1u;
state[stateOffset + ${TRACK_STATE_FRAME_LOW}u] = currentLow;
state[stateOffset + ${TRACK_STATE_FRAME_HIGH}u] = currentHigh;
`;
