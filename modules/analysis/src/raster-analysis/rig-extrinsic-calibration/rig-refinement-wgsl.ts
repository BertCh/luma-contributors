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
    principal.w > 0.0 && finiteVec3(rotation) && finiteVec3(translation));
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
// A metric step can be below one ULP even when the optimum is a metre away.
const MAXIMUM_QUANTIZED_EXPANSION_COUNT = 32u;
const RIG_DIAGONAL_DAMPING = 0.0001;
alias RigNormal = array<f32, ${dimension * dimension}>;
alias RigVector = array<f32, ${dimension}>;
alias RigTangent = array<f32, 6>;
alias RigCameraIndices = array<u32, CAMERA_COUNT>;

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
fn applyRigStep(pose: RigidPose, angular: vec3f, translation: vec3f, centerRetraction: bool) -> RigidPose {
  let squaredAngle = dot(angular, angular);
  let halfAngle = 0.5 * sqrt(squaredAngle);
  var factor = 0.5 - squaredAngle / 48.0;
  if (squaredAngle > 1e-4) { factor = 0.5 * sin(halfAngle) / halfAngle; }
  let increment = normalize(vec4f(factor * angular, cos(halfAngle)));
  return RigidPose(composeRigRotation(increment, pose.rotation),
    select(rotateRigVector(increment, pose.translation), pose.translation, centerRetraction) + translation);
}

fn dotRigTangent(first: RigTangent, second: RigTangent) -> f32 {
  return dot(vec3f(first[0], first[1], first[2]), vec3f(second[0], second[1], second[2])) +
    dot(vec3f(first[3], first[4], first[5]), vec3f(second[3], second[4], second[5]));
}

// Parameterize stiff chains by motions of whole subtrees. A shared motion of
// both endpoints cancels exactly in an edge residual. Each selected tree edge
// sees its own relative rotation about the right endpoint, with zero lever.
fn getRigSubtrees(
  edgesReached: u32, masks: ptr<function, RigCameraIndices>,
  pivots: ptr<function, RigCameraIndices>, order: ptr<function, RigCameraIndices>
) {
  var parents: RigCameraIndices;
  var visited = 1u;
  var count = 0u;
  for (var rank = 1u; rank < CAMERA_COUNT; rank++) {
    var best = EDGE_COUNT;
    var support = 0u;
    for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
      let edge = readRigEdge(edgeIndex);
      if (!edgeIsAnchored(edge, edgesReached)) { continue; }
      let leftReached = (visited & cameraBit(edge.leftCamera)) != 0u;
      let rightReached = (visited & cameraBit(edge.rightCamera)) != 0u;
      if (leftReached != rightReached && (best == EDGE_COUNT || edge.support > support)) {
        best = edgeIndex;
        support = edge.support;
      }
    }
    if (best == EDGE_COUNT) { break; }
    let edge = readRigEdge(best);
    let leftReached = (visited & cameraBit(edge.leftCamera)) != 0u;
    let child = select(edge.leftCamera, edge.rightCamera, leftReached);
    let parent = select(edge.rightCamera, edge.leftCamera, leftReached);
    parents[child] = parent;
    (*masks)[child] = cameraBit(child);
    (*pivots)[child] = edge.rightCamera;
    (*order)[count] = child;
    visited |= cameraBit(child);
    count++;
  }
  for (var rank = count; rank > 0u; rank--) {
    let child = (*order)[rank - 1u];
    (*masks)[parents[child]] |= (*masks)[child];
  }
}

fn accumulateRigEdge(
  lower: ptr<function, RigNormal>, rightHandSide: ptr<function, RigVector>,
  gradientBounds: ptr<function, RigVector>,
  edge: RigEdge, leftPose: RigidPose, rightPose: RigidPose, translationScale: f32, huber: f32,
  centerRetraction: bool, hierarchy: bool, poses: ptr<function, RigPoses>,
  masks: ptr<function, RigCameraIndices>, pivots: ptr<function, RigCameraIndices>
) -> bool {
  let error = edgeRigResidual(relativeRigPose(leftPose, rightPose), edge);
  if (!error.differentiable) { return false; }
  let residual = rigTangent(error.rotation, error.translation / translationScale);
  let radius = sqrt(dotRigTangent(residual, residual));
  if (!isFiniteValue(radius)) { return false; }
  let weight = huber / max(huber, radius);

  var columns: array<RigTangent, DIMENSION>;
  var variables: array<u32, DIMENSION>;
  var count = 0u;
  for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
    let mask = select(cameraBit(camera), (*masks)[camera], hierarchy);
    let affectsLeft = (mask & cameraBit(edge.leftCamera)) != 0u;
    let affectsRight = (mask & cameraBit(edge.rightCamera)) != 0u;
    if (affectsLeft == affectsRight) { continue; }
    let sign = select(-1.0, 1.0, affectsRight);
    let baseline = select(rightPose.translation - leftPose.translation, vec3f(0.0), affectsRight);
    let centerLever = select(baseline, rightPose.translation - (*poses)[(*pivots)[camera]].translation, hierarchy);
    let lever = select(rightPose.translation, centerLever, centerRetraction);
    for (var component = 0u; component < 6u; component++) {
      var angular = vec3f(0.0);
      var translation = vec3f(0.0);
      if (component < 3u) { angular[component] = sign; }
      else { translation[component - 3u] = sign * translationScale; }
      // Ri^-1 Rj changes on the right by Rj^-1 omega. The position derivative
      // is Ri^-1 (omega x tj + v). Perturbing the left endpoint reverses both signs.
      let rotationDirection = rotateRigVector(conjugateRigRotation(rightPose.rotation), angular);
      let positionDirection = rotateRigVector(conjugateRigRotation(leftPose.rotation),
        cross(angular, lever) + translation);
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

fn rigLossChange(previous: RigTangent, trial: RigTangent, huber: f32, motion: vec3f, useMotion: bool) -> f32 {
  let oldRadius = sqrt(dotRigTangent(previous, previous));
  let newRadius = sqrt(dotRigTangent(trial, trial));
  var squaredChange = 0.0;
  for (var component = 0u; component < 6u; component++) {
    squaredChange += (trial[component] - previous[component]) * (trial[component] + previous[component]);
  }
  if (useMotion) {
    // Subtract the two predicted positions before the large measurement. A far
    // clipped residual can otherwise round to the same word on both trials.
    let oldPosition = vec3f(previous[3], previous[4], previous[5]);
    squaredChange =
      (trial[0] - previous[0]) * (trial[0] + previous[0]) +
      (trial[1] - previous[1]) * (trial[1] + previous[1]) +
      (trial[2] - previous[2]) * (trial[2] + previous[2]) +
      dot(motion, 2.0 * oldPosition + motion);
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
  translationScale: f32, huber: f32, useMotion: bool
) -> f32 {
  var change = 0.0;
  for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
    let edge = readRigEdge(edgeIndex);
    if (!edgeIsAnchored(edge, reached)) { continue; }
    let oldPrediction = relativeRigPose((*poses)[edge.leftCamera], (*poses)[edge.rightCamera]);
    let newPrediction = relativeRigPose((*trial)[edge.leftCamera], (*trial)[edge.rightCamera]);
    let previous = edgeRigResidual(oldPrediction, edge);
    let proposal = edgeRigResidual(newPrediction, edge);
    if (!previous.differentiable || !proposal.differentiable) { return getNaN(); }
    change += rigLossChange(rigTangent(previous.rotation, previous.translation / translationScale),
      rigTangent(proposal.rotation, proposal.translation / translationScale), huber,
      (newPrediction.translation - oldPrediction.translation) / translationScale, useMotion);
  }
  return change;
}

fn applyRigTrial(
  poses: ptr<function, RigPoses>, trial: ptr<function, RigPoses>, step: ptr<function, RigVector>,
  fraction: f32, translationScale: f32, centerRetraction: bool, hierarchy: bool,
  masks: ptr<function, RigCameraIndices>, pivots: ptr<function, RigCameraIndices>,
  order: ptr<function, RigCameraIndices>
) {
  if (hierarchy) {
    for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
      (*trial)[camera] = RigidPose((*poses)[camera].rotation, (*poses)[camera].translation);
    }
    // Descendants move first. Moving a parent afterwards rotates the whole subtree.
    for (var rank = CAMERA_COUNT - 1u; rank > 0u; rank--) {
      let root = (*order)[rank - 1u];
      if (root == 0u) { continue; }
      let base = 6u * (root - 1u);
      let angular = fraction * vec3f((*step)[base], (*step)[base + 1u], (*step)[base + 2u]);
      let linear = (fraction * translationScale) * vec3f((*step)[base + 3u], (*step)[base + 4u], (*step)[base + 5u]);
      if (all(angular == vec3f(0.0)) && all(linear == vec3f(0.0))) { continue; }
      let pivot = (*poses)[(*pivots)[root]].translation;
      for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
        if (((*masks)[root] & cameraBit(camera)) == 0u) { continue; }
        let pose = (*trial)[camera];
        let local = applyRigStep(RigidPose(pose.rotation, pose.translation - pivot), angular, linear, false);
        (*trial)[camera] = RigidPose(local.rotation, pivot + local.translation);
      }
    }
    return;
  }
  (*trial)[0] = (*poses)[0];
  for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
    let base = 6u * (camera - 1u);
    (*trial)[camera] = applyRigStep((*poses)[camera],
      fraction * vec3f((*step)[base], (*step)[base + 1u], (*step)[base + 2u]),
      (fraction * translationScale) * vec3f((*step)[base + 3u], (*step)[base + 4u], (*step)[base + 5u]),
      centerRetraction
    );
  }
}

// Only certify a quantized minimum if no single adjacent translation word improves the loss.
fn isRoundedRigTranslationMinimum(
  poses: ptr<function, RigPoses>, reached: u32,
  translationScale: f32, huber: f32
) -> bool {
  var neighbour: RigPoses;
  for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
    neighbour[camera] = RigidPose((*poses)[camera].rotation, (*poses)[camera].translation);
  }
  for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
    if ((reached & cameraBit(camera)) == 0u) { continue; }
    let translation = (*poses)[camera].translation;
    for (var axis = 0u; axis < 3u; axis++) {
      let current = translation[axis];
      let bits = bitcast<u32>(current);
      // For zero the adjacent subnormals are both below the arithmetic's usable scale.
      if (current == 0.0) { continue; }
      var position = translation;
      for (var direction = 0u; direction < 2u; direction++) {
        position[axis] = bitcast<f32>(select(bits - 1u, bits + 1u, direction == 1u));
        neighbour[camera] = RigidPose((*poses)[camera].rotation, position);
        let loss = getRigTrialChange(poses, &neighbour, reached, translationScale, huber, true);
        if (!isFiniteValue(loss) || loss < 0.0) { return false; }
      }
      neighbour[camera] = RigidPose((*poses)[camera].rotation, translation);
    }
  }
  return true;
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
  var centerRetraction = false;
  for (var camera = 0u; camera < CAMERA_COUNT; camera++) {
    poses[camera] = readRigPose(camera);
    let scaledCentre = poses[camera].translation / translationScale;
    // Beyond this lever the diagonal damping costs as much as a unit angular
    // residual, even for a rotation compensated by translation. Work at the centres.
    centerRetraction = centerRetraction || dot(scaledCentre, scaledCentre) * RIG_DIAGONAL_DAMPING > 1.0;
  }
  var hierarchy = false;
  var masks: RigCameraIndices;
  var pivots: RigCameraIndices;
  var order: RigCameraIndices;
  if (centerRetraction) {
    for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
      let edge = readRigEdge(edgeIndex);
      if (edge.leftCamera == 0u || !edgeIsAnchored(edge, reached)) { continue; }
      let lever = (poses[edge.rightCamera].translation - poses[edge.leftCamera].translation) / translationScale;
      hierarchy = hierarchy || dot(lever, lever) * RIG_DIAGONAL_DAMPING > 1.0;
    }
    if (hierarchy) { getRigSubtrees(reached, &masks, &pivots, &order); }
  }
  for (var edgeIndex = 0u; edgeIndex < EDGE_COUNT; edgeIndex++) {
    let edge = readRigEdge(edgeIndex);
    if (!edgeIsAnchored(edge, reached)) { continue; }
    if (!accumulateRigEdge(&lower, &step, &gradientBounds, edge, poses[edge.leftCamera], poses[edge.rightCamera],
      translationScale, huber, centerRetraction, hierarchy, &poses, &masks, &pivots)) { return 2u; }
  }
  var stationary = true;
  var angularStationary = true;
  // The relative floor allows float32 pose quantization near small Huber radii.
  let gradientTolerance = max(tolerance, ${RIG_HUBER_GRADIENT_TOLERANCE_FLOOR});
  for (var component = 0u; component < DIMENSION; component++) {
    let withinBound = abs(step[component]) <= gradientTolerance * gradientBounds[component];
    stationary = stationary && withinBound;
    angularStationary = angularStationary && (component % 6u >= 3u || withinBound);
    let diagonal = component * (DIMENSION + 1u);
    let camera = 1u + component / 6u;
    if ((reached & cameraBit(camera)) == 0u) {
      lower[diagonal] = 1.0;
    } else {
      lower[diagonal] *= 1.0 + RIG_DIAGONAL_DAMPING;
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
  if (hierarchy) {
    // A descendant receives all of its ancestor's rotations. Bound their
    // composition by the sum of the angles before capping the trial.
    for (var camera = 1u; camera < CAMERA_COUNT; camera++) {
      var totalAngle = 0.0;
      for (var root = 1u; root < CAMERA_COUNT; root++) {
        if ((masks[root] & cameraBit(camera)) == 0u) { continue; }
        let base = 6u * (root - 1u);
        totalAngle += length(vec3f(step[base], step[base + 1u], step[base + 2u]));
      }
      maximumAngle = max(maximumAngle, totalAngle);
    }
  } else {
    for (var base = 0u; base < DIMENSION; base += 6u) {
      maximumAngle = max(maximumAngle, length(vec3f(step[base], step[base + 1u], step[base + 2u])));
    }
  }
  var fraction = 1.0 / max(1.0, 2.0 * maximumAngle);
  for (var attempt = 0u; attempt < MAXIMUM_TRIAL_COUNT; attempt++) {
    applyRigTrial(&poses, &trial, &step, fraction, translationScale, centerRetraction, hierarchy, &masks, &pivots, &order);
    var change = getRigTrialChange(&poses, &trial, reached, translationScale, huber, false);
    // Keep the ordinary loss path for descending trials. Check a stalled trial
    // with position differences that have not already lost bits to a far edge.
    let useMotion = change >= 0.0;
    if (useMotion) { change = getRigTrialChange(&poses, &trial, reached, translationScale, huber, true); }
    var acceptedFraction = fraction;
    // A nonzero step can round back to the same pose. Try to reach a representable
    // neighbour before backtracking; every smaller step would also round away.
    let quantized = attempt == 0u && change == 0.0;
    if (quantized) {
      for (var expansion = 1u; expansion < MAXIMUM_QUANTIZED_EXPANSION_COUNT; expansion++) {
        acceptedFraction *= 2.0;
        if (acceptedFraction * maximumAngle > 0.5) { break; }
        applyRigTrial(&poses, &trial, &step, acceptedFraction, translationScale, centerRetraction, hierarchy, &masks, &pivots, &order);
        change = getRigTrialChange(&poses, &trial, reached, translationScale, huber, true);
        if (change != 0.0) { break; }
      }
    }
    if (isFiniteValue(change) && change < 0.0) {
      // A small step with a nonstationary gradient can waste iterations in clipped Huber regions.
      // Extend only while the actual loss improves and the trial stays within the angular cap.
      if (attempt == 0u && (maximumComponent <= tolerance || quantized)) {
        var bestChange = change;
        var extendedFraction = acceptedFraction;
        var extended: RigPoses;
        let expansionLimit = select(MAXIMUM_TRIAL_COUNT, MAXIMUM_QUANTIZED_EXPANSION_COUNT, quantized);
        for (var expansion = 1u; expansion < expansionLimit; expansion++) {
          extendedFraction *= 2.0;
          if (extendedFraction * maximumAngle > 0.5) { break; }
          applyRigTrial(&poses, &extended, &step, extendedFraction, translationScale, centerRetraction, hierarchy, &masks, &pivots, &order);
          let extendedChange = getRigTrialChange(&poses, &extended, reached, translationScale, huber, useMotion);
          if (quantized && extendedChange == bestChange) { continue; }
          if (!isFiniteValue(extendedChange) || extendedChange >= bestChange) { break; }
          bestChange = extendedChange;
          acceptedFraction = extendedFraction;
        }
        applyRigTrial(&poses, &trial, &step, acceptedFraction, translationScale, centerRetraction, hierarchy, &masks, &pivots, &order);
      }
      for (var camera = 1u; camera < CAMERA_COUNT; camera++) { writeRigPose(camera, trial[camera]); }
      return 0u;
    }
    fraction *= 0.5;
  }
  // Rotation must still pass the gradient check when translation is limited by its float32 grid.
  if (angularStationary && maximumComponent <= tolerance &&
      isRoundedRigTranslationMinimum(&poses, reached, translationScale, huber)) {
    return 1u;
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
