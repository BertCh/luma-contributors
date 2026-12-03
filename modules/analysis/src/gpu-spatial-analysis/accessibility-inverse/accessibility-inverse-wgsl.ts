// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  ACCESSIBILITY_INVERSE_MAXIMUM_MAGNITUDE,
  ACCESSIBILITY_INVERSE_MINIMUM_POSITIVE,
  ACCESSIBILITY_INVERSE_PARAMETER_INDEX
} from './accessibility-inverse-parameters';

export const ACCESSIBILITY_INVERSE_STATE_LENGTH = 4;
export const ACCESSIBILITY_INVERSE_STATE_WGSL = /* wgsl */ `
const PARAMETERS_VALID: u32 = 0u;
const VALIDITY: u32 = 1u;
const CONVERGED: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`;

export const ACCESSIBILITY_INVERSE_EXTRA_SEGMENT_COUNT = 5;

export function getAccessibilityInverseSegmentWGSL(coordinateCount: number): string {
  return /* wgsl */ `
const COORDINATE_COUNT: u32 = ${coordinateCount}u;
const LOSS_SEGMENT: u32 = COORDINATE_COUNT;
const VALID_COUNT_SEGMENT: u32 = LOSS_SEGMENT + 1u;
const INVALID_COUNT_SEGMENT: u32 = LOSS_SEGMENT + 2u;
const FAILURE_SEGMENT: u32 = LOSS_SEGMENT + 3u;
const NONZERO_RESIDUAL_SEGMENT: u32 = LOSS_SEGMENT + 4u;
const CONTRIBUTION_SEGMENT_COUNT: u32 = COORDINATE_COUNT + ${ACCESSIBILITY_INVERSE_EXTRA_SEGMENT_COUNT}u;
`;
}

export const ACCESSIBILITY_INVERSE_PARAMETER_WGSL = /* wgsl */ `
const TEMPERATURE: u32 = ${ACCESSIBILITY_INVERSE_PARAMETER_INDEX.temperature}u;
const DISTANCE_SMOOTHING: u32 = ${ACCESSIBILITY_INVERSE_PARAMETER_INDEX.distanceSmoothing}u;
const LEARNING_RATE: u32 = ${ACCESSIBILITY_INVERSE_PARAMETER_INDEX.learningRate}u;
const LOSS_TOLERANCE: u32 = ${ACCESSIBILITY_INVERSE_PARAMETER_INDEX.lossTolerance}u;
`;

export const ACCESSIBILITY_INVERSE_ENVELOPE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_MAGNITUDE: f32 = ${getWGSLFloatLiteral(ACCESSIBILITY_INVERSE_MAXIMUM_MAGNITUDE)};
const MINIMUM_POSITIVE: f32 = ${getWGSLFloatLiteral(ACCESSIBILITY_INVERSE_MINIMUM_POSITIVE)};

fn isAccessibilityValueInRange(value: f32, minimum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= MAXIMUM_MAGNITUDE;
}

fn isAccessibilityPositionInRange(position: vec2f) -> bool {
  return isAccessibilityValueInRange(position.x, -MAXIMUM_MAGNITUDE)
    && isAccessibilityValueInRange(position.y, -MAXIMUM_MAGNITUDE);
}
`;

export const ACCESSIBILITY_OBSERVATION_KIND_WGSL = /* wgsl */ `
const OBSERVATION_MASKED: u32 = 0u;
const OBSERVATION_USABLE: u32 = 1u;
const OBSERVATION_INVALID: u32 = 2u;
`;

export function getAccessibilityObservationInitializationWGSL(hasMask: boolean): string {
  return /* wgsl */ `
  ${
    hasMask
      ? `if (mask[maskOffset + index] == 0u) {
    observationKinds[observationKindsOffset + index] = OBSERVATION_MASKED;
    return;
  }`
      : ''
  }
  let row = positionsOffset + 2u * index;
  let position = vec2f(positions[row], positions[row + 1u]);
  let observed = observations[observationsOffset + index];
  if (!isAccessibilityPositionInRange(position) || !isAccessibilityValueInRange(observed, 0.0)) {
    observationKinds[observationKindsOffset + index] = OBSERVATION_INVALID;
    return;
  }
  observationKinds[observationKindsOffset + index] = OBSERVATION_USABLE;
  for (var coordinate = 0u; coordinate < COORDINATE_COUNT; coordinate++) {
    let localCoordinate = initialFacilities[initialFacilitiesOffset + coordinate] - position[coordinate % 2u];
    localPositions[localPositionsOffset + index * COORDINATE_COUNT + coordinate] = localCoordinate;
  }
`;
}

export function getAccessibilityInverseForwardWGSL(facilityCount: number): string {
  return /* wgsl */ `
const FACILITY_COUNT: u32 = ${facilityCount}u;
${ACCESSIBILITY_INVERSE_ENVELOPE_WGSL}
${ACCESSIBILITY_INVERSE_PARAMETER_WGSL}
${ACCESSIBILITY_OBSERVATION_KIND_WGSL}

struct AccessibilityEvaluation {
  valid: bool,
  residual: f32,
  derivatives: array<vec2f, FACILITY_COUNT>,
}

// Rationalize norm - observed. Factoring the largest component against the observed
// distance avoids rounding the small squared components away before subtracting.
fn getDistanceResidual(displacement: vec2f, smoothing: f32, distanceValue: f32, observed: f32) -> f32 {
  let largestAxis = max(abs(displacement.x), abs(displacement.y));
  let smallerAxis = min(abs(displacement.x), abs(displacement.y));
  let primary = max(largestAxis, smoothing);
  let secondary = min(largestAxis, smoothing);
  if (secondary == 0.0 && smallerAxis == 0.0) { return primary - observed; }
  if (primary == observed) {
    return (secondary * secondary + smallerAxis * smallerAxis) / (distanceValue + observed);
  }
  let squaredDifference = ((primary - observed) * (primary + observed) +
    secondary * secondary) + smallerAxis * smallerAxis;
  return squaredDifference / (distanceValue + observed);
}

// exp(-gap) - 1 loses the leading term for small gaps. Retain it with the fourth-order series.
fn getWeightDelta(gap: f32, weight: f32) -> f32 {
  if (gap > 0.01) { return weight - 1.0; }
  return -gap * (1.0 - gap * (0.5 - gap * (1.0 / 6.0 - gap * 0.0416666667)));
}

fn getLogMeanWeight(weightSum: f32, weightDeltaSum: f32) -> f32 {
  let meanDelta = weightDeltaSum / f32(FACILITY_COUNT);
  if (meanDelta < -0.01) { return log(weightSum / f32(FACILITY_COUNT)); }
  return meanDelta * (1.0 - meanDelta * (0.5 - meanDelta * (1.0 / 3.0 - meanDelta * 0.25)));
}

fn evaluateAccessibilityObservation(observation: u32) -> AccessibilityEvaluation {
  var evaluation: AccessibilityEvaluation;
  let observed = observations[observationsOffset + observation];
  let smoothing = parameters[parametersOffset + DISTANCE_SMOOTHING];
  let temperature = parameters[parametersOffset + TEMPERATURE];
  var distances: array<f32, FACILITY_COUNT>;
  var displacements: array<vec2f, FACILITY_COUNT>;
  var minimumDistance = 3.402823466e+38;
  var minimumResidual = 3.402823466e+38;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let coordinate = 2u * facility;
    let initial = initialFacilitiesOffset + coordinate;
    let origin = vec2f(initialFacilities[initial], initialFacilities[initial + 1u]);
    let offset = weightsOffset + coordinate;
    let facilityOffset = vec2f(weights[offset], weights[offset + 1u]);
    if (!isAccessibilityPositionInRange(origin) || !isAccessibilityPositionInRange(origin + facilityOffset)) {
      return evaluation;
    }
    // The projected-coordinate subtraction was stored in a separate pass. The compiler cannot
    // reassociate it with the Adam offset and round away a small update in world coordinates.
    let localWord = localPositionsOffset + observation * COORDINATE_COUNT + coordinate;
    let displacement = vec2f(localPositions[localWord], localPositions[localWord + 1u]) + facilityOffset;
    displacements[facility] = displacement;
    let distanceValue = sqrt(dot(displacement, displacement) + smoothing * smoothing);
    distances[facility] = distanceValue;
    if (distanceValue <= minimumDistance) {
      let residual = getDistanceResidual(displacement, smoothing, distanceValue, observed);
      minimumResidual = select(min(minimumResidual, residual), residual, distanceValue < minimumDistance);
      minimumDistance = distanceValue;
    }
  }

  var exponentialWeights: array<f32, FACILITY_COUNT>;
  var weightSum = 0.0;
  var weightDeltaSum = 0.0;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let scaledGap = (distances[facility] - minimumDistance) / temperature;
    let weight = exp(-scaledGap);
    exponentialWeights[facility] = weight;
    weightSum += weight;
    weightDeltaSum += getWeightDelta(scaledGap, weight);
  }
  evaluation.residual = minimumResidual - temperature * getLogMeanWeight(weightSum, weightDeltaSum);
  evaluation.valid = isFiniteValue(evaluation.residual);
  // Differentiate the prediction here. Only the loss gradient multiplies by the residual.
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let probability = exponentialWeights[facility] / weightSum;
    evaluation.derivatives[facility] = probability * (displacements[facility] / distances[facility]);
  }
  return evaluation;
}
`;
}

export const ACCESSIBILITY_CONTRIBUTION_DECLARATIONS_WGSL = /* wgsl */ `
fn storeContribution(segment: u32, observation: u32, value: f32) {
  contributions[contributionsOffset + segment * INVOCATION_COUNT + observation] = value;
}

fn clearObservation(observation: u32, invalidCount: f32, failure: f32) {
  for (var segment = 0u; segment < CONTRIBUTION_SEGMENT_COUNT; segment++) {
    storeContribution(segment, observation, 0.0);
  }
  storeContribution(INVALID_COUNT_SEGMENT, observation, invalidCount);
  storeContribution(FAILURE_SEGMENT, observation, failure);
}
`;

export const ACCESSIBILITY_CONTRIBUTION_BODY_WGSL = /* wgsl */ `
  let kind = observationKinds[observationKindsOffset + index];
  if (kind != OBSERVATION_USABLE || state[stateOffset + PARAMETERS_VALID] == 0u) {
    clearObservation(index, select(0.0, 1.0, kind == OBSERVATION_INVALID), 0.0);
    return;
  }
  var evaluation = evaluateAccessibilityObservation(index);
  if (!evaluation.valid) {
    clearObservation(index, 0.0, 1.0);
    return;
  }
  let residual = evaluation.residual;
  storeContribution(LOSS_SEGMENT, index, 0.5 * residual * residual);
  storeContribution(VALID_COUNT_SEGMENT, index, 1.0);
  storeContribution(INVALID_COUNT_SEGMENT, index, 0.0);
  storeContribution(FAILURE_SEGMENT, index, 0.0);
  let residualBits = bitcast<u32>(residual) & 0x7fffffffu;
  storeContribution(NONZERO_RESIDUAL_SEGMENT, index, select(0.0, 1.0, residualBits != 0u));
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let contribution = residual * evaluation.derivatives[facility];
    storeContribution(2u * facility, index, contribution.x);
    storeContribution(2u * facility + 1u, index, contribution.y);
  }
`;
