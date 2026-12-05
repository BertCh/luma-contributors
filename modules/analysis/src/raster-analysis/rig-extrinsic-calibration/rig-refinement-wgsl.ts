// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {
  RIG_CALIBRATION_STATUS,
  RIG_HUBER_GRADIENT_TOLERANCE_FLOOR
} from './rig-extrinsic-calibration-parameters';

export const RIG_CONTROL_WORDS = 6;

export const RIG_CONTROL_WGSL = /* wgsl */ `
const REACHED_CAMERAS = 0u;
const FAILURE = 1u;
const ITERATION_COUNT = 2u;
const CONVERGED = 3u;
const INPUT_INCOMPLETE = 4u;
const ALL_EDGES_USABLE = 5u;
const RIG_RUNNING = ${RIG_CALIBRATION_STATUS.ok}u;
const RIG_INVALID_INPUT = ${RIG_CALIBRATION_STATUS.invalidInput}u;
const RIG_NUMERICAL_FAILURE = ${RIG_CALIBRATION_STATUS.numericalFailure}u;
const RIG_PARTIAL = ${RIG_CALIBRATION_STATUS.partial}u;
const RIG_NOT_CONVERGED = ${RIG_CALIBRATION_STATUS.notConverged}u;
`;

export function getRigGraphWGSL(cameraCount: number, edgeCount: number): string {
  return /* wgsl */ `
const CAMERA_COUNT = ${cameraCount}u;
const EDGE_COUNT = ${edgeCount}u;
const ALL_CAMERAS = (1u << CAMERA_COUNT) - 1u;

alias RigPoses = array<RigidPose, CAMERA_COUNT>;
struct RigEdge {
  leftCamera: u32,
  rightCamera: u32,
  code: u32,
  support: u32,
  measurement: RigidPose,
}

fn cameraBit(camera: u32) -> u32 { return 1u << camera; }

fn readRigEdge(edgeIndex: u32) -> RigEdge {
  let offset = edgesOffset + edgeIndex * EDGE_WORDS;
  return RigEdge(
    edges[offset], edges[offset + 1u], edges[offset + 2u], edges[offset + 3u],
    RigidPose(
      vec4f(bitcast<f32>(edges[offset + 4u]), bitcast<f32>(edges[offset + 5u]),
        bitcast<f32>(edges[offset + 6u]), bitcast<f32>(edges[offset + 7u])),
      vec3f(bitcast<f32>(edges[offset + 8u]), bitcast<f32>(edges[offset + 9u]),
        bitcast<f32>(edges[offset + 10u]))
    )
  );
}

fn edgeIsAnchored(edge: RigEdge, reached: u32) -> bool {
  let endpoints = cameraBit(edge.leftCamera) | cameraBit(edge.rightCamera);
  return edge.code == EDGE_OK && (reached & endpoints) == endpoints;
}

struct RigResidual {
  rotation: vec3f,
  translation: vec3f,
  differentiable: bool,
}

fn edgeRigResidual(predicted: RigidPose, edge: RigEdge) -> RigResidual {
  let quaternion = composeRigRotation(conjugateRigRotation(edge.measurement.rotation), predicted.rotation);
  let principal = select(quaternion, -quaternion, quaternion.w < 0.0);
  let sine = length(principal.xyz);
  var rotation = 2.0 * principal.xyz;
  if (sine > 1e-5) { rotation *= guardedAtan2(sine, principal.w) / sine; }
  let translation = predicted.translation - edge.measurement.translation;
  // The principal rotation log has no derivative at angle pi.
  return RigResidual(rotation, translation,
    principal.w > 1e-6 && finiteVec3(rotation) && finiteVec3(translation));
}
`;
}

export const READ_RIG_POSE_WGSL = /* wgsl */ `
${getGPUCameraRecordLoadWGSL('retained', 'quaternionPose', 'readRetainedPoseWords')}
fn readRigPose(camera: u32) -> RigidPose {
  let words = readRetainedPoseWords(retainedOffset + camera * POSE_WORDS);
  let translation = ${GPU_QUATERNION_POSE_RECORD_LAYOUT.translation}u;
  return RigidPose(
    vec4f(words[0], words[1], words[2], words[3]),
    vec3f(words[translation], words[translation + 1u], words[translation + 2u])
  );
}
`;

export const WRITE_RIG_POSE_WGSL = /* wgsl */ `
fn writeRigPose(camera: u32, pose: RigidPose) {
  let offset = retainedOffset + camera * POSE_WORDS;
  let words = rigPoseWords(pose);
  for (var word = 0u; word < POSE_WORDS; word++) {
    retained[offset + word] = words[word];
  }
}
`;

export function getSeedRigBody(arm: string, disarm: string): string {
  return /* wgsl */ `
var reached = 1u;
var poses: RigPoses;
for (var camera = 0u; camera < CAMERA_COUNT; camera++) { poses[camera] = rigIdentityPose(); }
var inputIncomplete = false;
var allUsable = true;
for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
  let edge = readRigEdge(edgeIndex);
  inputIncomplete = inputIncomplete || edge.code == EDGE_INPUT_INCOMPLETE;
  allUsable = allUsable && edge.code == EDGE_OK;
}
let parametersValid = rigParametersAreValid();
if (parametersValid) {
  // Highest-support spanning tree of the anchored component, ties in caller order.
  for (var attempt = 1u; attempt < CAMERA_COUNT; attempt++) {
    var best = EDGE_COUNT;
    var support = 0u;
    for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
      let edge = readRigEdge(edgeIndex);
      if (edge.code != EDGE_OK) { continue; }
      let leftReached = (reached & cameraBit(edge.leftCamera)) != 0u;
      let rightReached = (reached & cameraBit(edge.rightCamera)) != 0u;
      if (leftReached != rightReached && (best == EDGE_COUNT || edge.support > support)) {
        best = edgeIndex;
        support = edge.support;
      }
    }
    if (best == EDGE_COUNT) { break; }
    let edge = readRigEdge(best);
    if ((reached & cameraBit(edge.leftCamera)) != 0u) {
      poses[edge.rightCamera] = composeRigPose(poses[edge.leftCamera], edge.measurement);
      reached |= cameraBit(edge.rightCamera);
    } else {
      poses[edge.leftCamera] = composeRigPose(poses[edge.rightCamera], inverseRigPose(edge.measurement));
      reached |= cameraBit(edge.leftCamera);
    }
  }
}
for (var camera = 0u; camera < CAMERA_COUNT; camera++) { writeRigPose(camera, poses[camera]); }
control[controlOffset + REACHED_CAMERAS] = reached;
control[controlOffset + FAILURE] = select(RIG_INVALID_INPUT, RIG_RUNNING, parametersValid);
control[controlOffset + ITERATION_COUNT] = 0u;
control[controlOffset + CONVERGED] = 0u;
control[controlOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
control[controlOffset + ALL_EDGES_USABLE] = u32(allUsable);
${arm}
if (!parametersValid || reached == 1u) { ${disarm} }
`;
}

export function getRigRefinementWGSL(cameraCount: number): string {
  const dimension = 6 * (cameraCount - 1);
  return /* wgsl */ `
${getDenseCholeskyWGSL(dimension)}
const DIMENSION = ${dimension}u;
const MAXIMUM_TRIAL_COUNT = 8u;
alias RigNormal = array<f32, ${dimension * dimension}>;
alias RigVector = array<f32, ${dimension}>;
alias RigTangent = array<f32, 6>;

fn rigTangent(rotation: vec3f, translation: vec3f) -> RigTangent {
  return RigTangent(rotation.x, rotation.y, rotation.z, translation.x, translation.y, translation.z);
}

// Derivative of the principal SO(3) log under a right perturbation of its argument.
fn rightRigRotationLogDerivative(rotation: vec3f, direction: vec3f) -> vec3f {
  let squaredAngle = dot(rotation, rotation);
  var coefficient = 1.0 / 12.0 + squaredAngle / 720.0;
  if (squaredAngle > 0.01) {
    let halfAngle = 0.5 * sqrt(squaredAngle);
    coefficient = (1.0 - halfAngle * cos(halfAngle) / sin(halfAngle)) / squaredAngle;
  }
  let firstCross = cross(rotation, direction);
  return direction + 0.5 * firstCross + coefficient * cross(rotation, firstCross);
}

// Same local left retraction as GPUPoseLeastSquares, in the rig frame.
fn applyRigStep(pose: RigidPose, angular: vec3f, translation: vec3f) -> RigidPose {
  let squaredAngle = dot(angular, angular);
  let halfAngle = 0.5 * sqrt(squaredAngle);
  var factor = 0.5 - squaredAngle / 48.0;
  if (squaredAngle > 1e-4) { factor = 0.5 * sin(halfAngle) / halfAngle; }
  let increment = normalize(vec4f(factor * angular, cos(halfAngle)));
  return RigidPose(composeRigRotation(increment, pose.rotation),
    rotateRigVector(increment, pose.translation) + translation);
}

fn dotRigTangent(first: RigTangent, second: RigTangent) -> f32 {
  return dot(vec3f(first[0], first[1], first[2]), vec3f(second[0], second[1], second[2])) +
    dot(vec3f(first[3], first[4], first[5]), vec3f(second[3], second[4], second[5]));
}

fn accumulateRigEdge(
  lower: ptr<function, RigNormal>, rightHandSide: ptr<function, RigVector>,
  gradientBounds: ptr<function, RigVector>,
  edge: RigEdge, leftPose: RigidPose, rightPose: RigidPose, translationScale: f32, huber: f32
) -> bool {
  let error = edgeRigResidual(relativeRigPose(leftPose, rightPose), edge);
  if (!error.differentiable) { return false; }
  let residual = rigTangent(error.rotation, error.translation / translationScale);
  let radius = sqrt(dotRigTangent(residual, residual));
  if (!isFiniteValue(radius)) { return false; }
  let weight = huber / max(huber, radius);

  var columns: array<RigTangent, 12>;
  var variables: array<u32, 12>;
  var count = 0u;
  for (var side = 0u; side < 2u; side++) {
    let camera = select(edge.leftCamera, edge.rightCamera, side == 1u);
    if (camera == 0u) { continue; }
    for (var component = 0u; component < 6u; component++) {
      let sign = select(-1.0, 1.0, side == 1u);
      var angular = vec3f(0.0);
      var translation = vec3f(0.0);
      if (component < 3u) { angular[component] = sign; }
      else { translation[component - 3u] = sign * translationScale; }
      // Ri^-1 Rj changes on the right by Rj^-1 omega. The position derivative
      // is Ri^-1 (omega x tj + v). Perturbing the left endpoint reverses both signs.
      let rotationDirection = rotateRigVector(conjugateRigRotation(rightPose.rotation), angular);
      let positionDirection = rotateRigVector(conjugateRigRotation(leftPose.rotation),
        cross(angular, rightPose.translation) + translation);
      columns[count] = rigTangent(rightRigRotationLogDerivative(error.rotation, rotationDirection),
        positionDirection / translationScale);
      variables[count] = 6u * (camera - 1u) + component;
      count++;
    }
  }
  for (var first = 0u; first < count; first++) {
    let upstream = variables[first];
    let column = columns[first];
    (*rightHandSide)[upstream] -= weight * dotRigTangent(column, residual);
    // A Huber edge contributes at most huber * ||J_column|| to this component.
    (*gradientBounds)[upstream] += huber * sqrt(dotRigTangent(column, column));
    for (var second = 0u; second <= first; second++) {
      let downstream = variables[second];
      let row = max(upstream, downstream);
      let entry = min(upstream, downstream);
      (*lower)[row * DIMENSION + entry] += weight * dotRigTangent(column, columns[second]);
    }
  }
  return true;
}

fn rigLossChange(previous: RigTangent, trial: RigTangent, huber: f32) -> f32 {
  let oldRadius = sqrt(dotRigTangent(previous, previous));
  let newRadius = sqrt(dotRigTangent(trial, trial));
  var squaredChange = 0.0;
  for (var component = 0u; component < 6u; component++) {
    squaredChange += (trial[component] - previous[component]) * (trial[component] + previous[component]);
  }
  if (min(oldRadius, newRadius) >= huber) {
    return huber * squaredChange / (oldRadius + newRadius);
  }
  if (oldRadius > huber) {
    return huber * (huber - oldRadius) + 0.5 * (newRadius - huber) * (newRadius + huber);
  }
  if (newRadius > huber) {
    return huber * (newRadius - huber) + 0.5 * (huber - oldRadius) * (huber + oldRadius);
  }
  return 0.5 * squaredChange;
}

fn getRigTrialChange(
  poses: ptr<function, RigPoses>, trial: ptr<function, RigPoses>, reached: u32,
  translationScale: f32, huber: f32
) -> f32 {
  var change = 0.0;
  for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
    let edge = readRigEdge(edgeIndex);
    if (!edgeIsAnchored(edge, reached)) { continue; }
    let previous = edgeRigResidual(relativeRigPose((*poses)[edge.leftCamera], (*poses)[edge.rightCamera]), edge);
    let proposal = edgeRigResidual(relativeRigPose((*trial)[edge.leftCamera], (*trial)[edge.rightCamera]), edge);
    if (!previous.differentiable || !proposal.differentiable) { return getNaN(); }
    change += rigLossChange(rigTangent(previous.rotation, previous.translation / translationScale),
      rigTangent(proposal.rotation, proposal.translation / translationScale), huber);
  }
  return change;
}

fn applyRigTrial(
  poses: ptr<function, RigPoses>, trial: ptr<function, RigPoses>, step: ptr<function, RigVector>,
  fraction: f32, translationScale: f32
) {
  (*trial)[0] = (*poses)[0];
  for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
    let base = 6u * (camera - 1u);
    (*trial)[camera] = applyRigStep((*poses)[camera],
      fraction * vec3f((*step)[base], (*step)[base + 1u], (*step)[base + 2u]),
      (fraction * translationScale) * vec3f((*step)[base + 3u], (*step)[base + 4u], (*step)[base + 5u])
    );
  }
}

fn rigRefinementStep(reached: u32) -> u32 {
  let translationScale = rigParameter(6u);
  let huber = rigParameter(5u);
  let tolerance = rigParameter(7u);
  var lower: RigNormal;
  var step: RigVector;
  var gradientBounds: RigVector;
  var poses: RigPoses;
  var trial: RigPoses;
  for (var camera = 0u; camera < CAMERA_COUNT; camera++) { poses[camera] = readRigPose(camera); }
  for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
    let edge = readRigEdge(edgeIndex);
    if (!edgeIsAnchored(edge, reached)) { continue; }
    if (!accumulateRigEdge(&lower, &step, &gradientBounds, edge, poses[edge.leftCamera], poses[edge.rightCamera],
      translationScale, huber)) { return 2u; }
  }
  var stationary = true;
  // The relative floor allows float32 pose quantization near small Huber radii.
  let gradientTolerance = max(tolerance, ${RIG_HUBER_GRADIENT_TOLERANCE_FLOOR});
  for (var component = 0u; component < DIMENSION; component++) {
    stationary = stationary && abs(step[component]) <= gradientTolerance * gradientBounds[component];
    let diagonal = component * (DIMENSION + 1u);
    let camera = 1u + component / 6u;
    if ((reached & cameraBit(camera)) == 0u) {
      lower[diagonal] = 1.0;
    } else {
      lower[diagonal] *= 1.0001;
    }
  }
  var factor = factorDenseCholesky_${dimension}(&lower, DIMENSION, true, 0.0);
  if (factor.status != 0u || !solveDenseCholesky_${dimension}(&lower, &factor, &step)) { return 2u; }
  var maximumComponent = 0.0;
  for (var component = 0u; component < DIMENSION; component++) {
    maximumComponent = max(maximumComponent, abs(step[component]));
  }
  if (maximumComponent <= tolerance && stationary) { return 1u; }

  // Cap large angles before backtracking so a weak initialization cannot jump around the log cut.
  var maximumAngle = 0.0;
  for (var base = 0u; base < DIMENSION; base += 6u) {
    maximumAngle = max(maximumAngle, length(vec3f(step[base], step[base + 1u], step[base + 2u])));
  }
  var fraction = 1.0 / max(1.0, 2.0 * maximumAngle);
  for (var attempt = 0u; attempt < MAXIMUM_TRIAL_COUNT; attempt++) {
    applyRigTrial(&poses, &trial, &step, fraction, translationScale);
    let change = getRigTrialChange(&poses, &trial, reached, translationScale, huber);
    if (isFiniteValue(change) && change < 0.0) {
      // A small step with a nonstationary gradient can waste iterations in clipped Huber regions.
      // Extend only while the actual loss improves and the trial stays within the angular cap.
      if (attempt == 0u && maximumComponent <= tolerance) {
        var bestChange = change;
        var extendedFraction = fraction;
        var extended: RigPoses;
        for (var expansion = 1u; expansion < MAXIMUM_TRIAL_COUNT; expansion++) {
          extendedFraction *= 2.0;
          if (extendedFraction * maximumAngle > 0.5) { break; }
          applyRigTrial(&poses, &extended, &step, extendedFraction, translationScale);
          let extendedChange = getRigTrialChange(&poses, &extended, reached, translationScale, huber);
          if (!isFiniteValue(extendedChange) || extendedChange >= bestChange) { break; }
          bestChange = extendedChange;
          trial = extended;
        }
      }
      for (var camera = 1u; camera < CAMERA_COUNT; camera++) { writeRigPose(camera, trial[camera]); }
      return 0u;
    }
    fraction *= 0.5;
  }
  return 2u;
}
`;
}

export const RIG_REFINE_BODY = /* wgsl */ `
let outcome = rigRefinementStep(control[controlOffset + REACHED_CAMERAS]);
control[controlOffset + ITERATION_COUNT]++;
control[controlOffset + CONVERGED] = u32(outcome == 1u);
if (outcome == 2u) { control[controlOffset + FAILURE] = RIG_NUMERICAL_FAILURE; }
`;

export const RIG_PUBLISH_CAMERAS_BODY = /* wgsl */ `
let reached = control[controlOffset + REACHED_CAMERAS];
let usable = (reached & cameraBit(index)) != 0u;
let pose = readRigPose(index);
let words = makePoseRecord(quaternionToRotation(pose.rotation), pose.translation);
let offset = cameraToRigOutOffset + index * ${GPU_POSE_RECORD_LAYOUT.wordCount}u;
for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
  cameraToRigOut[offset + word] = select(getNaN(), words[word], usable);
}
validityOut[validityOutOffset + index] = u32(usable);
var count = 0u;
var squared = vec2f(0.0);
var finite = vec2<bool>(true);
if (usable) {
  for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
    let edge = readRigEdge(edgeIndex);
    if ((edge.leftCamera != index && edge.rightCamera != index) || !edgeIsAnchored(edge, reached)) { continue; }
    let prediction = relativeRigPose(readRigPose(edge.leftCamera), readRigPose(edge.rightCamera));
    let error = edgeRigResidual(prediction, edge);
    let rotation = error.rotation;
    let translation = error.translation;
    let terms = vec2f(dot(rotation, rotation), dot(translation, translation));
    squared += terms;
    finite = vec2<bool>(finite.x && isFiniteValue(terms.x), finite.y && isFiniteValue(terms.y));
    count++;
  }
}
let residualOffset = residualsOutOffset + 2u * index;
let residual = select(vec2f(getNaN()), sqrt(squared / f32(max(1u, count))),
  vec2<bool>(finite.x && isFiniteValue(squared.x) && count != 0u,
    finite.y && isFiniteValue(squared.y) && count != 0u));
residualsOut[residualOffset] = residual.x;
residualsOut[residualOffset + 1u] = residual.y;
edgeCountsOut[edgeCountsOutOffset + index] = count;
`;

export const RIG_PUBLISH_STATUS_BODY = /* wgsl */ `
let connected = control[controlOffset + REACHED_CAMERAS] == ALL_CAMERAS;
let hasConstraints = control[controlOffset + REACHED_CAMERAS] != 1u;
let failure = control[controlOffset + FAILURE];
let iterations = control[controlOffset + ITERATION_COUNT];
let converged = control[controlOffset + CONVERGED] != 0u;
let exhausted = failure == RIG_RUNNING && hasConstraints && !converged && iterations == MAXIMUM_ITERATIONS;
var code = failure;
if (failure == RIG_RUNNING) {
  if (!connected) {
    code = RIG_PARTIAL;
  } else if (exhausted) {
    code = RIG_NOT_CONVERGED;
  }
}
codeOut[codeOutOffset] = code;
completeOut[completeOutOffset] = u32(connected && converged &&
  control[controlOffset + ALL_EDGES_USABLE] != 0u);
inputIncompleteOut[inputIncompleteOutOffset] = control[controlOffset + INPUT_INCOMPLETE];
iterationCountOut[iterationCountOutOffset] = iterations;
convergedOut[convergedOutOffset] = u32(converged);
iterationLimitReachedOut[iterationLimitReachedOutOffset] = u32(exhausted);
`;
