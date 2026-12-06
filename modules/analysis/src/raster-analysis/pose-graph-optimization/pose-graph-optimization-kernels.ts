// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {POSE_GRAPH_LIE_WGSL} from './pose-graph-lie-wgsl';
import {
  POSE_GRAPH_MAXIMUM_DAMPING,
  POSE_GRAPH_MAXIMUM_LOSS_SCALE,
  POSE_GRAPH_MAXIMUM_NODE_DEGREE,
  POSE_GRAPH_MINIMUM_DAMPING,
  POSE_GRAPH_MINIMUM_LOSS_SCALE,
  POSE_GRAPH_MINIMUM_TOLERANCE,
  POSE_GRAPH_TERMINATION
} from './pose-graph-optimization-parameters';

// Three 6x6 blocks, two pairs of right-hand sides, loss and a paired whitened residual.
export const EDGE_BLOCK_WORDS = 145;
export const NODE_TERM_WORDS = 5;
export const EDGE_TERM_WORDS = 4;
// Each pose owns its damped diagonal block, equilibrated Cholesky factor and scales.
export const NODE_SYSTEM_WORDS = 78;
export const NODE_ITERATE_WORDS = 30;
export const CONTROL_WORDS = 11;
export const TOPOLOGY_STATE_WORDS = 4;

export const POSE_GRAPH_TOPOLOGY_WGSL = /* wgsl */ `
const TOPOLOGY_INVALID: u32 = 0u;
const REACHED_COUNT: u32 = 1u;
const PREVIOUS_REACHED_COUNT: u32 = 2u;
const INITIAL_NUMERICAL_FAILURE: u32 = 3u;
`;

export const POSE_GRAPH_CONTROL_WGSL = /* wgsl */ `
const WORKING: u32 = 0xffffffffu;
const CONVERGED: u32 = ${POSE_GRAPH_TERMINATION.ok}u;
const MAX_ITERATIONS: u32 = ${POSE_GRAPH_TERMINATION.notConverged}u;
const DIVERGED: u32 = ${POSE_GRAPH_TERMINATION.diverged}u;
const SINGULAR: u32 = ${POSE_GRAPH_TERMINATION.singular}u;
const INVALID_INPUT: u32 = ${POSE_GRAPH_TERMINATION.invalidInput}u;

const OUTCOME: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const LINEAR_OUTCOME: u32 = 2u;
const DAMPING: u32 = 3u;
const OBJECTIVE: u32 = 4u;
const INITIAL_RESIDUAL_SQUARED: u32 = 5u;
const RHO: u32 = 6u;
const ALPHA: u32 = 7u;
const BETA: u32 = 8u;
const ACCEPTED: u32 = 9u;
const HAS_ACCEPTED: u32 = 10u;

fn controlFloat(word: u32) -> f32 {
  return bitcast<f32>(control[controlOffset + word]);
}
`;

export const POSE_GRAPH_PARAMETER_WGSL = /* wgsl */ `
fn parameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}
`;

export const POSE_GRAPH_INITIALIZE_BODY = /* wgsl */ `
  let loss = parameters[parametersOffset];
  let lossScale = parameter(1u);
  let damping = parameter(2u);
  let gradientTolerance = parameter(3u);
  let linearTolerance = parameter(4u);
  let valid = (loss == 0u || loss == 0x3f800000u || loss == 0x40000000u) &&
    lossScale >= ${POSE_GRAPH_MINIMUM_LOSS_SCALE} && lossScale <= ${POSE_GRAPH_MAXIMUM_LOSS_SCALE} &&
    (damping == 0.0 || (damping >= ${POSE_GRAPH_MINIMUM_DAMPING} && damping <= ${POSE_GRAPH_MAXIMUM_DAMPING})) &&
    gradientTolerance >= ${POSE_GRAPH_MINIMUM_TOLERANCE} && gradientTolerance <= 1.0 &&
    linearTolerance >= ${POSE_GRAPH_MINIMUM_TOLERANCE} && linearTolerance <= 1.0 &&
    isFiniteValue(lossScale) && isFiniteValue(damping) &&
    isFiniteValue(gradientTolerance) && isFiniteValue(linearTolerance);
  atomicStore(&topologyState[topologyStateOffset + TOPOLOGY_INVALID], select(1u, 0u, valid));
  atomicStore(&topologyState[topologyStateOffset + REACHED_COUNT], 1u);
  atomicStore(&topologyState[topologyStateOffset + PREVIOUS_REACHED_COUNT], 1u);
  atomicStore(&topologyState[topologyStateOffset + INITIAL_NUMERICAL_FAILURE], 0u);
  control[controlOffset + OUTCOME] = WORKING;
  control[controlOffset + ITERATION_COUNT] = 0u;
  control[controlOffset + HAS_ACCEPTED] = 0u;
  control[controlOffset + DAMPING] = bitcast<u32>(damping);
  control[controlOffset + OBJECTIVE] = bitcast<u32>(getNaN());
`;

/** Internal quaternions share their float32 scratch with the raw-word proposal kernels. */
export function loadPoseWGSL(name: string): string {
  return /* wgsl */ `
fn load_${name}(row: u32) -> RigidPose {
  let first = ${name}Offset + row * ${GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount}u;
  return RigidPose(
    vec4f(bitcast<f32>(${name}[first]), bitcast<f32>(${name}[first + 1u]),
      bitcast<f32>(${name}[first + 2u]), bitcast<f32>(${name}[first + 3u])),
    vec3f(bitcast<f32>(${name}[first + 4u]), bitcast<f32>(${name}[first + 5u]),
      bitcast<f32>(${name}[first + 6u]))
  );
}
`;
}

export const POSE_GRAPH_VALIDATE_NODES_WGSL = /* wgsl */ `
override EDGE_COUNT: u32;
${POSE_GRAPH_TOPOLOGY_WGSL}
${POSE_GRAPH_LIE_WGSL}
${loadPoseWGSL('poses')}
`;

export const POSE_GRAPH_VALIDATE_NODES_BODY = /* wgsl */ `
  let first = rowOffsets[rowOffsetsOffset + index];
  let end = rowOffsets[rowOffsetsOffset + index + 1u];
  var valid = poseIsValid(load_poses(index)) && first <= end && end <= 2u * EDGE_COUNT &&
    end - first <= ${POSE_GRAPH_MAXIMUM_NODE_DEGREE}u &&
    (index != 0u || first == 0u) &&
    (index + 1u != INVOCATION_COUNT || end == 2u * EDGE_COUNT);
  if (valid) {
    var previous = 0u;
    // Each incidence is 2 * edge + side (source 0, destination 1).
    // Valid ownership and strict order make every one of the 2E slots unique.
    for (var slot = first; slot < end; slot++) {
      let incidence = incidences[incidencesOffset + slot];
      if (incidence >= 2u * EDGE_COUNT || (slot != first && incidence <= previous)) {
        valid = false;
        break;
      }
      if (edgeNodes[edgeNodesOffset + incidence] != index) {
        valid = false;
        break;
      }
      previous = incidence;
    }
  }
  if (!valid) { atomicOr(&topologyState[topologyStateOffset + TOPOLOGY_INVALID], 1u); }
  let reached = select(0u, 1u, index == 0u);
  reach[reachOffset + index * 2u] = reached;
  reach[reachOffset + index * 2u + 1u] = reached;
`;

export const POSE_GRAPH_REACH_WGSL = /* wgsl */ `
override READ_SIDE: u32;
${POSE_GRAPH_TOPOLOGY_WGSL}
`;

export const POSE_GRAPH_REACH_BODY = /* wgsl */ `
  let first = rowOffsets[rowOffsetsOffset + index];
  let end = rowOffsets[rowOffsetsOffset + index + 1u];
  let previous = reach[reachOffset + index * 2u + READ_SIDE];
  var reached = previous;
  if (previous == 0u) {
    for (var slot = first; slot < end; slot++) {
      let incidence = incidences[incidencesOffset + slot];
      let neighbor = edgeNodes[edgeNodesOffset + (incidence ^ 1u)];
      if (reach[reachOffset + neighbor * 2u + READ_SIDE] != 0u) {
        reached = 1u;
        break;
      }
    }
  }
  reach[reachOffset + index * 2u + (1u - READ_SIDE)] = reached;
  if (previous == 0u && reached != 0u) {
    atomicAdd(&topologyState[topologyStateOffset + REACHED_COUNT], 1u);
  }
`;

const LOSS_WGSL = /* wgsl */ `
${POSE_GRAPH_PARAMETER_WGSL}
struct EdgeLoss {
  objective: f32,
  weight: f32,
}

fn getEdgeLoss(squared: f32) -> EdgeLoss {
  let kind = parameter(0u);
  let scale = parameter(1u);
  if (kind == 0.0) { return EdgeLoss(0.5 * squared, 1.0); }
  let radius = sqrt(squared);
  if (kind == 1.0) {
    if (radius <= scale) { return EdgeLoss(0.5 * squared, 1.0); }
    return EdgeLoss(scale * (radius - 0.5 * scale), scale / radius);
  }
  if (radius > scale) {
    let inverseRatio = scale / radius;
    let inverseSquared = inverseRatio * inverseRatio;
    let objective = 0.5 * scale * scale *
      (2.0 * (log(radius) - log(scale)) + log(1.0 + inverseSquared));
    return EdgeLoss(objective, inverseSquared / (1.0 + inverseSquared));
  }
  let ratio = radius / scale;
  let ratioSquared = ratio * ratio;
  if (ratioSquared < 0.01) {
    let series = 1.0 - ratioSquared * (0.5 - ratioSquared * (1.0 / 3.0 - 0.25 * ratioSquared));
    return EdgeLoss(0.5 * squared * series, 1.0 / (1.0 + ratioSquared));
  }
  return EdgeLoss(0.5 * scale * scale * log(1.0 + ratioSquared), 1.0 / (1.0 + ratioSquared));
}

fn whiten(factor: PoseMatrix, value: PoseTangent) -> PoseTangent {
  var result: PoseTangent;
  for (var column = 0u; column < 6u; column++) {
    var sum = 0.0;
    for (var row = column; row < 6u; row++) {
      sum += factor[row * 6u + column] * value[row];
    }
    result[column] = sum;
  }
  return result;
}

fn dotTangent(left: PoseTangent, right: PoseTangent) -> f32 {
  var sum = 0.0;
  for (var word = 0u; word < 6u; word++) {
    sum += left[word] * right[word];
  }
  return sum;
}

fn getEdgeError(predicted: RigidPose, edge: u32) -> RigidPose {
  return relativePose(load_relativePoses(edge), predicted);
}
`;

export function edgeEvaluationWGSL(poseBinding: 'poses' | 'trialPoses'): string {
  return (
    POSE_GRAPH_LIE_WGSL +
    GET_NAN_WGSL +
    loadPoseWGSL(poseBinding) +
    loadPoseWGSL('relativePoses') +
    LOSS_WGSL +
    /* wgsl */ `
fn getPredictedPose(edge: u32) -> RigidPose {
  let first = edgeNodesOffset + edge * 2u;
  return relativePose(load_${poseBinding}(edgeNodes[first]), load_${poseBinding}(edgeNodes[first + 1u]));
}
`
  );
}

// Keep a low word through the relative transform, the Log translation and whitening.
// Orientation and the coefficients of their local linear maps remain float32.
export const POSE_GRAPH_WIDE_RESIDUAL_WGSL = /* wgsl */ `
alias WidePosition = array<vec2f, 3>;
alias WideTangent = array<vec2f, 6>;

fn wideRotation(rotation: vec4f, position: WidePosition) -> WidePosition {
  let first = rotatePoseVector(rotation, vec3f(1.0, 0.0, 0.0));
  let second = rotatePoseVector(rotation, vec3f(0.0, 1.0, 0.0));
  let third = rotatePoseVector(rotation, vec3f(0.0, 0.0, 1.0));
  var result: WidePosition;
  for (var row = 0u; row < 3u; row++) {
    result[row] = sum_fp64(
      sum_fp64(mul_fp64(position[0], vec2f(first[row], 0.0)),
        mul_fp64(position[1], vec2f(second[row], 0.0))),
      mul_fp64(position[2], vec2f(third[row], 0.0))
    );
  }
  return result;
}

fn wideErrorTranslation(source: RigidPose, destination: RigidPose, measurement: RigidPose) -> WidePosition {
  var difference: WidePosition;
  for (var word = 0u; word < 3u; word++) {
    difference[word] = sub_fp64(
      vec2f(destination.translation[word], 0.0), vec2f(source.translation[word], 0.0)
    );
  }
  var relative = wideRotation(conjugateQuaternion(normalize(source.rotation)), difference);
  for (var word = 0u; word < 3u; word++) {
    relative[word] = sub_fp64(relative[word], vec2f(measurement.translation[word], 0.0));
  }
  return wideRotation(conjugateQuaternion(normalize(measurement.rotation)), relative);
}

fn applyInverseLogTranslation(omega: vec3f, coefficient: f32, direction: vec3f) -> vec3f {
  let first = cross(omega, direction);
  return direction - 0.5 * first + coefficient * cross(omega, first);
}

fn whitenWideResidual(factor: PoseMatrix, logarithm: PoseLog, position: WidePosition) -> WideTangent {
  let omega = logarithm.twist.rotation;
  let coefficient = logarithm.inverseCoefficient;
  let first = applyInverseLogTranslation(omega, coefficient, vec3f(1.0, 0.0, 0.0));
  let second = applyInverseLogTranslation(omega, coefficient, vec3f(0.0, 1.0, 0.0));
  let third = applyInverseLogTranslation(omega, coefficient, vec3f(0.0, 0.0, 1.0));
  var residual: WideTangent;
  for (var row = 0u; row < 3u; row++) {
    residual[row] = vec2f(omega[row], 0.0);
    residual[row + 3u] = sum_fp64(
      sum_fp64(mul_fp64(position[0], vec2f(first[row], 0.0)),
        mul_fp64(position[1], vec2f(second[row], 0.0))),
      mul_fp64(position[2], vec2f(third[row], 0.0))
    );
  }
  var result: WideTangent;
  for (var column = 0u; column < 6u; column++) {
    for (var row = column; row < 6u; row++) {
      let coefficient = factor[row * 6u + column];
      result[column] = sum_fp64(result[column], mul_fp64(residual[row], vec2f(coefficient, 0.0)));
    }
  }
  return result;
}

fn squaredWideResidual(residual: WideTangent) -> f32 {
  // The ordinary objective is a float32 publication. Acceptance uses both words.
  var rounded: PoseTangent;
  for (var word = 0u; word < 6u; word++) { rounded[word] = residual[word].x; }
  return dotTangent(rounded, rounded);
}

fn getWideSquaredRadius(residual: WideTangent) -> vec2f {
  var sum = vec2f(0.0);
  for (var word = 0u; word < 6u; word++) {
    sum = sum_fp64(sum, mul_fp64(residual[word], residual[word]));
  }
  return sum;
}

fn getWideRadius(squared: vec2f, rounded: f32) -> vec2f {
  let radius = vec2f(rounded, 0.0);
  let remainder = sub_fp64(squared, mul_fp64(radius, radius));
  // Rationalize sqrt(squared) - rounded. Replacing the denominator by 2 * rounded
  // introduces a second-order error in the low word.
  return sum_fp64(radius, vec2f(remainder.x / (2.0 * rounded), 0.0));
}

fn dotWideResidual(column: PoseTangent, residual: WideTangent) -> vec2f {
  var total = vec2f(0.0);
  for (var word = 0u; word < 6u; word++) {
    total = sum_fp64(total, mul_fp64(vec2f(column[word], 0.0), residual[word]));
  }
  return total;
}

fn getEdgeLossChange(before: WideTangent, after: WideTangent, afterSquared: f32, fallback: f32) -> vec2f {
  // Keep both words of (r_trial - r_current) dot (r_trial + r_current).
  // A nearby proposal can change the objective even when the high residual words tie.
  var squaredChange = vec2f(0.0);
  for (var word = 0u; word < 6u; word++) {
    squaredChange = sum_fp64(squaredChange,
      mul_fp64(sub_fp64(after[word], before[word]), sum_fp64(after[word], before[word])));
  }
  if (!isFiniteValue(squaredChange.x) || !isFiniteValue(squaredChange.y)) {
    return vec2f(getNaN(), 0.0);
  }
  let kind = parameter(0u);
  if (kind == 0.0) { return squaredChange * 0.5; }
  let scale = parameter(1u);
  let beforeSquared = squaredWideResidual(before);
  if (kind == 1.0) {
    let beforeRadius = sqrt(beforeSquared);
    let afterRadius = sqrt(afterSquared);
    if (beforeRadius <= scale && afterRadius <= scale) { return squaredChange * 0.5; }
    if (beforeRadius >= scale && afterRadius >= scale) {
      return mul_fp64(squaredChange, vec2f(scale / (beforeRadius + afterRadius), 0.0));
    }
    let outerRadius = max(beforeRadius, afterRadius);
    if (scale < 0.5 * outerRadius) {
      // Subtract the two losses on the scale of the linear tail. Combining an outer
      // quadratic and an excess square here would cancel the entire Huber decrease.
      let beforeWideSquared = getWideSquaredRadius(before);
      let afterWideSquared = getWideSquaredRadius(after);
      let grows = afterRadius > scale;
      let outerSquared = select(beforeWideSquared, afterWideSquared, grows);
      let innerSquared = select(afterWideSquared, beforeWideSquared, grows);
      let offset = sum_fp64(mul_fp64(vec2f(scale, 0.0), vec2f(scale, 0.0)), innerSquared);
      let magnitude = sub_fp64(mul_fp64(vec2f(scale, 0.0), getWideRadius(outerSquared, outerRadius)),
        offset * 0.5);
      return select(-magnitude, magnitude, grows);
    }
    // Near the transition the excess square correction is small and retains the wide change.
    let outlying = outerRadius - scale;
    let correction = 0.5 * outlying * outlying;
    return sum_fp64(squaredChange * 0.5, vec2f(select(correction, -correction, afterRadius > scale), 0.0));
  }
  let scaleSquared = scale * scale;
  let denominator = scaleSquared + beforeSquared;
  let ratio = squaredChange.x / denominator;
  if (abs(ratio) <= 0.01) {
    let series = 1.0 - ratio * (0.5 - ratio * (1.0 / 3.0 - 0.25 * ratio));
    return mul_fp64(squaredChange, vec2f(0.5 * (scaleSquared / denominator) * series, 0.0));
  }
  if (isFiniteValue(ratio) && ratio > -0.99) {
    return vec2f(0.5 * scaleSquared * log(1.0 + ratio), 0.0);
  }
  return vec2f(fallback, 0.0);
}
`;

const LOAD_INFORMATION_FACTOR_WGSL = /* wgsl */ `
fn loadInformationFactor(edge: u32) -> PoseMatrix {
  var factor: PoseMatrix;
  for (var word = 0u; word < 36u; word++) {
    factor[word] = informationFactors[informationFactorsOffset + edge * 36u + word];
  }
  return factor;
}
`;

export const POSE_GRAPH_VALIDATE_EDGES_WGSL =
  POSE_GRAPH_LIE_WGSL +
  loadPoseWGSL('relativePoses') +
  POSE_GRAPH_TOPOLOGY_WGSL +
  getDenseCholeskyWGSL(6) +
  /* wgsl */ `
override NODE_COUNT: u32;
`;

export const POSE_GRAPH_VALIDATE_EDGES_BODY = /* wgsl */ `
  let source = edgeNodes[edgeNodesOffset + index * 2u];
  let destination = edgeNodes[edgeNodesOffset + index * 2u + 1u];
  if (source >= NODE_COUNT || destination >= NODE_COUNT || source == destination ||
      !poseIsValid(load_relativePoses(index))) {
    atomicOr(&topologyState[topologyStateOffset + TOPOLOGY_INVALID], 1u);
    return;
  }
  var factor: array<f32, 36>;
  var word = informationOffset + index * 21u;
  for (var row = 0u; row < 6u; row++) {
    for (var column = 0u; column <= row; column++) {
      factor[row * 6u + column] = bitcast<f32>(information[word]);
      word++;
    }
  }
  let factorization = factorDenseCholesky_6(&factor, 6u, false, 0.0);
  if (factorization.status != 0u) {
    atomicOr(&topologyState[topologyStateOffset + TOPOLOGY_INVALID], 1u);
    return;
  }
  for (var component = 0u; component < 36u; component++) {
    informationFactors[informationFactorsOffset + index * 36u + component] = factor[component];
  }
`;

export const POSE_GRAPH_INITIAL_OBJECTIVE_WGSL =
  edgeEvaluationWGSL('poses') +
  LOAD_INFORMATION_FACTOR_WGSL +
  POSE_GRAPH_WIDE_RESIDUAL_WGSL +
  POSE_GRAPH_TOPOLOGY_WGSL +
  GPU_CAMERA_GEOMETRY_WGSL +
  getGPUCameraRecordLoadWGSL('initialRecords', 'pose') +
  /* wgsl */ `
fn getWideCameraCentre(rotation: mat3x3f, translation: vec3f) -> WidePosition {
  var centre: WidePosition;
  for (var axis = 0u; axis < 3u; axis++) {
    let column = rotation[axis];
    centre[axis] = sum_fp64(sum_fp64(mul_fp64(vec2f(-column.x, 0.0), vec2f(translation.x, 0.0)),
      mul_fp64(vec2f(-column.y, 0.0), vec2f(translation.y, 0.0))),
      mul_fp64(vec2f(-column.z, 0.0), vec2f(translation.z, 0.0)));
  }
  return centre;
}

fn getInitialErrorTranslation(
  source: u32, destination: u32, sourcePose: RigidPose, measurement: RigidPose
) -> WidePosition {
  let sourceRecord = load_initialRecords(initialRecordsOffset + source * ${GPU_POSE_RECORD_LAYOUT.wordCount}u);
  let destinationRecord = load_initialRecords(initialRecordsOffset + destination * ${GPU_POSE_RECORD_LAYOUT.wordCount}u);
  let sourceRotation = poseRecordRotation(sourceRecord);
  let destinationRotation = poseRecordRotation(destinationRecord);
  let sourceTranslation = poseRecordTranslation(sourceRecord);
  let destinationTranslation = poseRecordTranslation(destinationRecord);
  var relative: WidePosition;
  if (all(sourceRotation[0] == destinationRotation[0]) &&
      all(sourceRotation[1] == destinationRotation[1]) &&
      all(sourceRotation[2] == destinationRotation[2])) {
    // A common rotation cancels. Do not rotate the public difference through two
    // rounded bases just to recover the source-frame translation.
    for (var axis = 0u; axis < 3u; axis++) {
      relative[axis] = sub_fp64(vec2f(sourceTranslation[axis], 0.0),
        vec2f(destinationTranslation[axis], 0.0));
    }
  } else {
    let sourceCentre = getWideCameraCentre(sourceRotation, sourceTranslation);
    let destinationCentre = getWideCameraCentre(destinationRotation, destinationTranslation);
    var difference: WidePosition;
    for (var axis = 0u; axis < 3u; axis++) {
      difference[axis] = sub_fp64(destinationCentre[axis], sourceCentre[axis]);
    }
    relative = wideRotation(conjugateQuaternion(normalize(sourcePose.rotation)), difference);
  }
  for (var axis = 0u; axis < 3u; axis++) {
    relative[axis] = sub_fp64(relative[axis], vec2f(measurement.translation[axis], 0.0));
  }
  return wideRotation(conjugateQuaternion(normalize(measurement.rotation)), relative);
}
`;

export const POSE_GRAPH_INITIAL_OBJECTIVE_BODY = /* wgsl */ `
  initialLoss[initialLossOffset + index] = 0.0;
  if (atomicLoad(&topologyState[topologyStateOffset + TOPOLOGY_INVALID]) != 0u) { return; }
  let source = edgeNodes[edgeNodesOffset + index * 2u];
  let destination = edgeNodes[edgeNodesOffset + index * 2u + 1u];
  let factor = loadInformationFactor(index);
  let sourcePose = load_poses(source);
  let destinationPose = load_poses(destination);
  let measurement = load_relativePoses(index);
  var error = getEdgeError(getPredictedPose(index), index);
  var logarithm = poseLog(error);
  let residual = whiten(factor, tangentWords(logarithm.twist));
  var squared = dotTangent(residual, residual);
  // Keep the established float32 objective where translation subtraction is well
  // conditioned. For a cancelled component consult the same paired residual as the solver.
  let operand = max(max(abs(sourcePose.translation), abs(destinationPose.translation)),
    abs(measurement.translation));
  let scale = max(operand.x, max(operand.y, operand.z));
  let sensitive = abs(error.translation) <= vec3f(scale * 0x1p-18f);
  if (scale > 0.0 && any(sensitive)) {
    let position = getInitialErrorTranslation(source, destination, sourcePose, measurement);
    let corrected = vec3f(position[0].x, position[1].x, position[2].x);
    if (any(select(vec3<bool>(false), corrected != error.translation, sensitive))) {
      error.translation = corrected;
      logarithm = poseLog(error);
      squared = squaredWideResidual(whitenWideResidual(factor, logarithm, position));
    }
  }
  let loss = getEdgeLoss(squared);
  if (!logarithm.valid || !isFiniteValue(squared) || !isFiniteValue(loss.objective)) {
    atomicOr(&topologyState[topologyStateOffset + INITIAL_NUMERICAL_FAILURE], 1u);
    return;
  }
  initialLoss[initialLossOffset + index] = loss.objective;
`;

export const POSE_GRAPH_LINEARIZE_WGSL =
  edgeEvaluationWGSL('poses') +
  LOAD_INFORMATION_FACTOR_WGSL +
  POSE_GRAPH_WIDE_RESIDUAL_WGSL +
  /* wgsl */ `
fn coordinateDirection(component: u32) -> PoseTwist {
  var direction: PoseTwist;
  if (component < 3u) {
    direction.rotation[component] = 1.0;
  } else {
    direction.translation[component - 3u] = 1.0;
  }
  return direction;
}
`;

export const POSE_GRAPH_LINEARIZE_BODY = /* wgsl */ `
  let base = edgeBlocksOffset + index * ${EDGE_BLOCK_WORDS}u;
  let predicted = getPredictedPose(index);
  let source = edgeNodes[edgeNodesOffset + index * 2u];
  let destination = edgeNodes[edgeNodesOffset + index * 2u + 1u];
  let position = wideErrorTranslation(load_poses(source), load_poses(destination), load_relativePoses(index));
  var error = getEdgeError(predicted, index);
  error.translation = vec3f(position[0].x, position[1].x, position[2].x);
  let logarithm = poseLog(error);
  let factor = loadInformationFactor(index);
  let residual = whitenWideResidual(factor, logarithm, position);
  let squared = squaredWideResidual(residual);
  let loss = getEdgeLoss(squared);
  var valid = logarithm.valid && logarithm.differentiable && isFiniteValue(squared) &&
    isFiniteValue(loss.objective) && isFiniteValue(loss.weight);
  let rootWeight = sqrt(loss.weight);
  var sourceColumns: array<PoseTangent, 6>;
  var destinationColumns: array<PoseTangent, 6>;
  for (var column = 0u; column < 6u; column++) {
    let direction = coordinateDirection(column);
    // E' = E Exp(delta_destination), or
    // E' = E Exp(-Ad_{predicted^-1} delta_source).
    let sourceDirection = negativeInverseAdjoint(predicted, direction);
    sourceColumns[column] =
      whiten(factor, tangentWords(rightLogDerivative(error, logarithm, sourceDirection)));
    destinationColumns[column] =
      whiten(factor, tangentWords(rightLogDerivative(error, logarithm, direction)));
    for (var component = 0u; component < 6u; component++) {
      sourceColumns[column][component] *= rootWeight;
      destinationColumns[column][component] *= rootWeight;
    }
  }
  var weightedResidual = residual;
  for (var word = 0u; word < 6u; word++) {
    weightedResidual[word] = mul_fp64(weightedResidual[word], vec2f(rootWeight, 0.0));
  }
  for (var row = 0u; row < 6u; row++) {
    let sourceRight = -dotWideResidual(sourceColumns[row], weightedResidual);
    let destinationRight = -dotWideResidual(destinationColumns[row], weightedResidual);
    edgeBlocks[base + 108u + row] = sourceRight.x;
    edgeBlocks[base + 114u + row] = destinationRight.x;
    edgeBlocks[base + 121u + row] = residual[row].x;
    edgeBlocks[base + 127u + row] = sourceRight.y;
    edgeBlocks[base + 133u + row] = destinationRight.y;
    edgeBlocks[base + 139u + row] = residual[row].y;
    valid = valid && isFiniteValue(sourceRight.x) && isFiniteValue(sourceRight.y) &&
      isFiniteValue(destinationRight.x) && isFiniteValue(destinationRight.y);
    for (var column = 0u; column < 6u; column++) {
      let word = row * 6u + column;
      let sourceBlock = dotTangent(sourceColumns[row], sourceColumns[column]);
      let destinationBlock = dotTangent(destinationColumns[row], destinationColumns[column]);
      let crossBlock = dotTangent(sourceColumns[row], destinationColumns[column]);
      edgeBlocks[base + word] = sourceBlock;
      edgeBlocks[base + 36u + word] = destinationBlock;
      edgeBlocks[base + 72u + word] = crossBlock;
      valid = valid && isFiniteValue(sourceBlock) &&
        isFiniteValue(destinationBlock) && isFiniteValue(crossBlock);
    }
  }
  edgeBlocks[base + 120u] = select(getNaN(), loss.objective, valid);
`;

export const POSE_GRAPH_TRIAL_LOSS_WGSL =
  edgeEvaluationWGSL('trialPoses') + LOAD_INFORMATION_FACTOR_WGSL + POSE_GRAPH_WIDE_RESIDUAL_WGSL;

export const POSE_GRAPH_TRIAL_LOSS_BODY = /* wgsl */ `
  let source = edgeNodes[edgeNodesOffset + index * 2u];
  let destination = edgeNodes[edgeNodesOffset + index * 2u + 1u];
  let position = wideErrorTranslation(load_trialPoses(source), load_trialPoses(destination), load_relativePoses(index));
  var error = getEdgeError(getPredictedPose(index), index);
  error.translation = vec3f(position[0].x, position[1].x, position[2].x);
  let logarithm = poseLog(error);
  let residual = whitenWideResidual(loadInformationFactor(index), logarithm, position);
  let squared = squaredWideResidual(residual);
  let loss = getEdgeLoss(squared);
  let base = edgeBlocksOffset + index * ${EDGE_BLOCK_WORDS}u;
  var currentResidual: WideTangent;
  for (var word = 0u; word < 6u; word++) {
    currentResidual[word] = vec2f(edgeBlocks[base + 121u + word], edgeBlocks[base + 139u + word]);
  }
  let difference = getEdgeLossChange(
    currentResidual, residual, squared, loss.objective - edgeBlocks[base + 120u]
  );
  let valid = poseIsValid(load_trialPoses(source)) && poseIsValid(load_trialPoses(destination)) &&
    logarithm.valid && isFiniteValue(squared) && isFiniteValue(loss.objective);
  // Sum differences directly so a small decrease can survive a tie in the rounded total.
  let usable = valid && isFiniteValue(difference.x) && isFiniteValue(difference.y);
  let first = edgeTermsOffset + index * ${EDGE_TERM_WORDS}u;
  edgeTerms[first] = select(0.0, loss.objective, usable);
  edgeTerms[first + 1u] = select(0.0, difference.x, usable);
  edgeTerms[first + 2u] = select(0.0, difference.y, usable);
  edgeTerms[first + 3u] = select(1.0, 0.0, usable);
`;

export const POSE_GRAPH_FINITE_WGSL = IS_FINITE_VALUE_WGSL + GET_NAN_WGSL;
