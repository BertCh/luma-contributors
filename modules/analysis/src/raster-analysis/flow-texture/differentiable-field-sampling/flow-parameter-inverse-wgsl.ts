// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_FLOW_FIT_COMPONENT,
  MAXIMUM_FLOW_PARAMETER,
  MAXIMUM_FLOW_SENSITIVITY,
  MINIMUM_NONZERO_FLOW_RESIDUAL_COMPONENT,
  MINIMUM_FLOW_SENSITIVITY
} from './field-sampling-parameters';

export const FLOW_INVERSE_STATE_WORD_COUNT = 12;
export const FLOW_INVERSE_PREDICTION_WORD_COUNT = 6;
export const FLOW_INVERSE_SEGMENT_COUNT = 10;

export const FLOW_INVERSE_STATE_WGSL = /* wgsl */ `
const TRIAL_PARAMETER: u32 = 0u;
const ACCEPTED_PARAMETER: u32 = 1u;
const ACCEPTED_LOSS: u32 = 2u;
const ACCEPTED_GRADIENT: u32 = 3u;
const ACCEPTED_SENSITIVITY: u32 = 4u;
const ITERATION_COUNT: u32 = 5u;
const FIT_VALIDITY: u32 = 6u;
const CONVERGED: u32 = 7u;
const INVALID_COUNT: u32 = 8u;
const STEP_SCALE: u32 = 9u;
const LAST_TRIAL_ACCEPTED: u32 = 10u;
const DESCENT_AVAILABLE: u32 = 11u;
`;

export const FLOW_INVERSE_SEGMENTS_WGSL = /* wgsl */ `
const SQUARED_ERROR_SEGMENT: u32 = 0u;
const ERROR_CHANGE_SEGMENT: u32 = 1u;
const LOWER_GRADIENT_SEGMENT: u32 = 2u;
const UPPER_GRADIENT_SEGMENT: u32 = 3u;
const LOWER_SENSITIVITY_SEGMENT: u32 = 4u;
const UPPER_SENSITIVITY_SEGMENT: u32 = 5u;
const LOWER_COUNT_SEGMENT: u32 = 6u;
const UPPER_COUNT_SEGMENT: u32 = 7u;
const VALID_COUNT_SEGMENT: u32 = 8u;
const INVALID_COUNT_SEGMENT: u32 = 9u;
`;

export const FLOW_INVERSE_PARAMETERS_WGSL = /* wgsl */ `
const INITIAL_PARAMETER: u32 = 4u;
const MINIMUM_PARAMETER: u32 = 5u;
const MAXIMUM_PARAMETER: u32 = 6u;
const LOSS_TOLERANCE: u32 = 7u;
const MINIMUM_SENSITIVITY: u32 = 8u;
`;

export const FLOW_INVERSE_VALIDATE_PARAMETERS_WGSL = /* wgsl */ `
fn areFitParametersValid() -> bool {
  let initial = parameters[parametersOffset + INITIAL_PARAMETER];
  let lower = parameters[parametersOffset + MINIMUM_PARAMETER];
  let upper = parameters[parametersOffset + MAXIMUM_PARAMETER];
  let tolerance = parameters[parametersOffset + LOSS_TOLERANCE];
  let sensitivityFloor = parameters[parametersOffset + MINIMUM_SENSITIVITY];
  return isValidFieldExtent(getFieldExtent()) &&
    isFiniteValue(initial) && isFiniteValue(lower) && isFiniteValue(upper) &&
    lower >= -${getWGSLFloatLiteral(MAXIMUM_FLOW_PARAMETER)} &&
    upper <= ${getWGSLFloatLiteral(MAXIMUM_FLOW_PARAMETER)} &&
    lower < upper && initial >= lower && initial <= upper &&
    isFiniteValue(tolerance) && tolerance >= 0.0 &&
    tolerance <= ${getWGSLFloatLiteral(MAXIMUM_FLOW_FIT_COMPONENT)} &&
    isFiniteValue(sensitivityFloor) &&
    sensitivityFloor >= ${getWGSLFloatLiteral(MINIMUM_FLOW_SENSITIVITY)} &&
    sensitivityFloor <= ${getWGSLFloatLiteral(MAXIMUM_FLOW_SENSITIVITY)};
}
`;

export const FLOW_INVERSE_ENVELOPE_WGSL = /* wgsl */ `
fn isUsablePair(value: vec2f) -> bool {
  return isFinitePair(value) && all(abs(value) <= vec2f(${getWGSLFloatLiteral(MAXIMUM_FLOW_FIT_COMPONENT)}));
}
`;

export const FLOW_INVERSE_LAG_DERIVATIVE_WGSL = /* wgsl */ `
fn getLagDerivative(local: vec2f, cellSize: vec2f, direction: vec2f, side: f32) -> vec2f {
  // The side determines which patch the lag change enters. The chain rule below
  // still uses the derivative with respect to increasing lag on BOTH sides.
  let indexDirection = side * sign(direction) * sign(cellSize);
  if ((local.x == 0.0 && indexDirection.x < 0.0) || (local.y == 0.0 && indexDirection.y < 0.0)) {
    return vec2f(getNaN());
  }
  let footprint = getFieldFootprint(local - vec2f(0.5), indexDirection);
  if (!footprint.validity) {
    return vec2f(getNaN());
  }
  var derivative = vec2f(0.0);
  if (footprint.interpolates.x && direction.x != 0.0) {
    derivative = getPositionDerivativeX(footprint, cellSize.x) * direction.x;
  }
  if (footprint.interpolates.y && direction.y != 0.0) {
    derivative += getPositionDerivativeY(footprint, cellSize.y) * direction.y;
  }
  return derivative;
}
`;

export const FLOW_INVERSE_PREDICTION_WGSL = /* wgsl */ `
  let positionWord = positionsOffset + 2u * index;
  let directionWord = directionsOffset + 2u * index;
  let direction = vec2f(directions[directionWord], directions[directionWord + 1u]);
  let basePosition = vec2f(positions[positionWord], positions[positionWord + 1u]);
  let predictionWord = predictionsOffset + ${FLOW_INVERSE_PREDICTION_WORD_COUNT}u * index;
  let acceptedWord = acceptedVelocitiesOffset + 2u * index;
  if (state[stateOffset + LAST_TRIAL_ACCEPTED] != 0.0) {
    // The preceding trial still occupies this row. Preserve it before overwriting
    // the trial scratch. Rejected trials leave the accepted velocity untouched.
    acceptedVelocities[acceptedWord] = predictions[predictionWord];
    acceptedVelocities[acceptedWord + 1u] = predictions[predictionWord + 1u];
  }
  var predicted = vec2f(getNaN());
  var lowerDerivative = vec2f(getNaN());
  var upperDerivative = vec2f(getNaN());
  if (isFinitePair(basePosition) && isUsablePair(direction)) {
    let parameter = state[stateOffset + TRIAL_PARAMETER];
    let position = basePosition + parameter * direction;
    if (isFinitePair(position)) {
      let extent = getFieldExtent();
      let forward = sampleField(position, extent);
      if (forward.z != 0.0 && isUsablePair(forward.xy)) {
        let local = (position - extent.xy) / extent.zw;
        let centre = local - vec2f(0.5);
        if (getFieldFootprint(centre, vec2f(0.0)).validity) {
          predicted = forward.xy;
          if (parameter > parameters[parametersOffset + MINIMUM_PARAMETER]) {
            lowerDerivative = getLagDerivative(local, extent.zw, direction, -1.0);
          }
          if (parameter < parameters[parametersOffset + MAXIMUM_PARAMETER]) {
            upperDerivative = getLagDerivative(local, extent.zw, direction, 1.0);
          }
        }
      }
    }
  }
  predictions[predictionWord] = predicted.x;
  predictions[predictionWord + 1u] = predicted.y;
  predictions[predictionWord + 2u] = lowerDerivative.x;
  predictions[predictionWord + 3u] = lowerDerivative.y;
  predictions[predictionWord + 4u] = upperDerivative.x;
  predictions[predictionWord + 5u] = upperDerivative.y;
`;

export const FLOW_INVERSE_RESIDUAL_WGSL = /* wgsl */ `
fn sameFloatWord(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}

fn isSupportedError(predicted: vec2f, observed: vec2f, error: vec2f) -> bool {
  let magnitude = max(abs(error.x), abs(error.y));
  return magnitude >= ${getWGSLFloatLiteral(MINIMUM_NONZERO_FLOW_RESIDUAL_COMPONENT)} ||
    (sameFloatWord(predicted.x, observed.x) && sameFloatWord(predicted.y, observed.y));
}
`;

export function getFlowInverseContributionWGSL(rowCount: number, hasMask: boolean): string {
  return /* wgsl */ `
  let predictionWord = predictionsOffset + ${FLOW_INVERSE_PREDICTION_WORD_COUNT}u * index;
  let observedWord = observedVelocitiesOffset + 2u * index;
  var squaredError = 0.0;
  var errorChange = 0.0;
  var lowerGradient = 0.0;
  var upperGradient = 0.0;
  var lowerSensitivity = 0.0;
  var upperSensitivity = 0.0;
  var lowerCount = 0.0;
  var upperCount = 0.0;
  var valid = 0.0;
  var invalid = 0.0;
  if (${hasMask ? 'mask[maskOffset + index] != 0u' : 'true'}) {
    let predicted = vec2f(predictions[predictionWord], predictions[predictionWord + 1u]);
    let observed = vec2f(observedVelocities[observedWord], observedVelocities[observedWord + 1u]);
    let error = predicted - observed;
    if (isUsablePair(predicted) && isUsablePair(observed) && isSupportedError(predicted, observed, error)) {
      squaredError = dot(error, error);
      if (state[stateOffset + ITERATION_COUNT] != 0.0) {
        let acceptedWord = acceptedVelocitiesOffset + 2u * index;
        let accepted = vec2f(acceptedVelocities[acceptedWord], acceptedVelocities[acceptedWord + 1u]);
        let acceptedError = accepted - observed;
        // Componentwise change of squared residuals. An unchanged component
        // contributes exactly zero even when it dominates both total losses.
        errorChange = dot(predicted - accepted, error + acceptedError);
      }
      let lowerDerivative = vec2f(predictions[predictionWord + 2u], predictions[predictionWord + 3u]);
      if (isUsablePair(lowerDerivative)) {
        lowerGradient = dot(error, lowerDerivative);
        lowerSensitivity = dot(lowerDerivative, lowerDerivative);
        lowerCount = 1.0;
      }
      let upperDerivative = vec2f(predictions[predictionWord + 4u], predictions[predictionWord + 5u]);
      if (isUsablePair(upperDerivative)) {
        upperGradient = dot(error, upperDerivative);
        upperSensitivity = dot(upperDerivative, upperDerivative);
        upperCount = 1.0;
      }
      valid = 1.0;
    } else {
      invalid = 1.0;
    }
  }
  let firstWord = contributionsOffset + index;
  contributions[firstWord + SQUARED_ERROR_SEGMENT * ${rowCount}u] = squaredError;
  contributions[firstWord + ERROR_CHANGE_SEGMENT * ${rowCount}u] = errorChange;
  contributions[firstWord + LOWER_GRADIENT_SEGMENT * ${rowCount}u] = lowerGradient;
  contributions[firstWord + UPPER_GRADIENT_SEGMENT * ${rowCount}u] = upperGradient;
  contributions[firstWord + LOWER_SENSITIVITY_SEGMENT * ${rowCount}u] = lowerSensitivity;
  contributions[firstWord + UPPER_SENSITIVITY_SEGMENT * ${rowCount}u] = upperSensitivity;
  contributions[firstWord + LOWER_COUNT_SEGMENT * ${rowCount}u] = lowerCount;
  contributions[firstWord + UPPER_COUNT_SEGMENT * ${rowCount}u] = upperCount;
  contributions[firstWord + VALID_COUNT_SEGMENT * ${rowCount}u] = valid;
  contributions[firstWord + INVALID_COUNT_SEGMENT * ${rowCount}u] = invalid;
`;
}

export function getFlowInverseControlWGSL(
  maximumIterations: number,
  nextDispatchWordCount: number,
  armNext: string
): string {
  return /* wgsl */ `
  let iteration = u32(state[stateOffset + ITERATION_COUNT]);
  let invalidCount = sums[sumsOffset + INVALID_COUNT_SEGMENT];
  let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  if (iteration == 0u) {
    state[stateOffset + INVALID_COUNT] = invalidCount;
    if (invalidCount != 0.0 || validCount == 0.0) { return; }
    state[stateOffset + FIT_VALIDITY] = 1.0;
  }
  let lower = parameters[parametersOffset + MINIMUM_PARAMETER];
  let upper = parameters[parametersOffset + MAXIMUM_PARAMETER];
  let accepted = iteration == 0u || (invalidCount == 0.0 && sums[sumsOffset + ERROR_CHANGE_SEGMENT] < 0.0);
  state[stateOffset + LAST_TRIAL_ACCEPTED] = select(0.0, 1.0, accepted);
  if (accepted) {
    let trialParameter = state[stateOffset + TRIAL_PARAMETER];
    let trialLoss = 0.5 * sums[sumsOffset + SQUARED_ERROR_SEGMENT] / validCount;
    let lowerAvailable = trialParameter > lower && sums[sumsOffset + LOWER_COUNT_SEGMENT] == validCount;
    let upperAvailable = trialParameter < upper && sums[sumsOffset + UPPER_COUNT_SEGMENT] == validCount;
    let lowerGradient = sums[sumsOffset + LOWER_GRADIENT_SEGMENT] / validCount;
    let upperGradient = sums[sumsOffset + UPPER_GRADIENT_SEGMENT] / validCount;
    let lowerSensitivity = sums[sumsOffset + LOWER_SENSITIVITY_SEGMENT] / validCount;
    let upperSensitivity = sums[sumsOffset + UPPER_SENSITIVITY_SEGMENT] / validCount;
    let sensitivityFloor = parameters[parametersOffset + MINIMUM_SENSITIVITY];
    let lowerDescent = lowerAvailable && lowerSensitivity >= sensitivityFloor && lowerGradient > 0.0;
    let upperDescent = upperAvailable && upperSensitivity >= sensitivityFloor && upperGradient < 0.0;
    // Prefer the steeper usable descent. With no ranked descent, report the most
    // sensitive available side. Never infer stationarity from an unavailable side.
    let useLower = lowerAvailable && (
      (lowerDescent && (!upperDescent || lowerGradient > -upperGradient)) ||
      (!lowerDescent && !upperDescent && (!upperAvailable || lowerSensitivity > upperSensitivity))
    );
    let chosenGradient = select(select(0.0, upperGradient, upperAvailable), lowerGradient, useLower);
    let chosenSensitivity = select(select(0.0, upperSensitivity, upperAvailable), lowerSensitivity, useLower);
    let stationary = (trialParameter == lower || (lowerAvailable && lowerGradient <= 0.0)) &&
      (trialParameter == upper || (upperAvailable && upperGradient >= 0.0));
    let converged = sqrt(2.0 * trialLoss) <= parameters[parametersOffset + LOSS_TOLERANCE] ||
      (chosenSensitivity >= sensitivityFloor && stationary);

    state[stateOffset + ACCEPTED_PARAMETER] = trialParameter;
    state[stateOffset + ACCEPTED_LOSS] = trialLoss;
    state[stateOffset + ACCEPTED_GRADIENT] = chosenGradient;
    state[stateOffset + ACCEPTED_SENSITIVITY] = chosenSensitivity;
    state[stateOffset + CONVERGED] = select(0.0, 1.0, converged);
    state[stateOffset + DESCENT_AVAILABLE] = select(0.0, 1.0, lowerDescent || upperDescent);
    state[stateOffset + STEP_SCALE] = 1.0;
  } else {
    state[stateOffset + STEP_SCALE] *= 0.5;
  }

  lossHistory[lossHistoryOffset + iteration] = state[stateOffset + ACCEPTED_LOSS];
  if (state[stateOffset + CONVERGED] != 0.0 || iteration >= ${maximumIterations}u ||
      state[stateOffset + DESCENT_AVAILABLE] == 0.0) { return; }

  let gradient = state[stateOffset + ACCEPTED_GRADIENT];
  let sensitivity = state[stateOffset + ACCEPTED_SENSITIVITY];
  let parameter = state[stateOffset + ACCEPTED_PARAMETER];

  // Bound the correction before dividing, including for very small nonzero sensitivity.
  var projected = parameter;
  if (gradient >= sensitivity * (parameter - lower)) {
    projected = lower;
  } else if (gradient <= sensitivity * (parameter - upper)) {
    projected = upper;
  } else {
    projected = clamp(parameter - gradient / sensitivity, lower, upper);
  }
  let stepScale = state[stateOffset + STEP_SCALE];
  var nextParameter = projected;
  if (stepScale != 1.0) {
    nextParameter = clamp(parameter + stepScale * (projected - parameter), lower, upper);
  }
  state[stateOffset + TRIAL_PARAMETER] = nextParameter;
  let nextIteration = iteration + 1u;
  state[stateOffset + ITERATION_COUNT] = f32(nextIteration);
  let nextWord = nextDispatchOffset + (nextIteration / 2u) * ${nextDispatchWordCount}u;
  ${armNext}
`;
}
