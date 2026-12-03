// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {TIME_STEP_PARAMETER_SLOT} from './adaptive-time-step-parameters';

export const TIME_STEP_CONTROL_WORD_COUNT = 7;
export const TIME_STEP_CELL_GATE_SLOT = 0;
export const TIME_STEP_DISPATCH_WORD_COUNT = 3;

export const TIME_STEP_CONTROL_WGSL = /* wgsl */ `
const ACCEPTED_COUNT: u32 = 0u;
const REJECTED_COUNT: u32 = 1u;
const RETRY_COUNT: u32 = 2u;
const RETRY_LIMIT_REACHED: u32 = 3u;
const VALIDITY: u32 = 4u;
const TIME_STEP: u32 = 5u;
const CFL_CAP: u32 = 6u;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
const MINIMUM_NORMAL: f32 = bitcast<f32>(MINIMUM_NORMAL_BITS);
const CELL_WORKGROUP_X: u32 = ${TIME_STEP_DISPATCH_WORD_COUNT * TIME_STEP_CELL_GATE_SLOT}u;
const DISPATCH_WORD_COUNT: u32 = ${TIME_STEP_DISPATCH_WORD_COUNT}u;
const UNUSABLE_COURANT_CODE: u32 = 0xffffffffu;
const NONFINITE_TRIAL_CODE: u32 = 0xfffffffeu;
`;

export const TIME_STEP_INITIALIZE_FIELD_WGSL = /* wgsl */ `
  let initialBits = initialValues[initialValuesOffset + index];
  values[valuesOffset + index] = initialBits;
  codes[codesOffset + index] = select(1u, 0u, isFiniteValue(bitcast<f32>(initialBits)));`;

export const TIME_STEP_NUMERICS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${TIME_STEP_CONTROL_WGSL}
const RATE_PARAMETER: u32 = ${TIME_STEP_PARAMETER_SLOT.cellCrossingRate}u;
const MAXIMUM_TIME_STEP_PARAMETER: u32 = ${TIME_STEP_PARAMETER_SLOT.maximumTimeStep}u;
const COURANT_PARAMETER: u32 = ${TIME_STEP_PARAMETER_SLOT.courantFactor}u;
const TOLERANCE_PARAMETER: u32 = ${TIME_STEP_PARAMETER_SLOT.errorTolerance}u;

fn magnitudeBits(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}
`;

export function getTimeStepInitializeControl(arm: string, disarm: string): string {
  return /* wgsl */ `
  if (index < MAXIMUM_STEPS) {
    acceptedTimeSteps[acceptedTimeStepsOffset + index] = 0.0;
  }
  if (index < MAXIMUM_ITERATIONS) {
    let dispatchWord = index * DISPATCH_WORD_COUNT;
    decisionDispatch[decisionDispatchOffset + dispatchWord] = 0u;
    decisionDispatch[decisionDispatchOffset + dispatchWord + 1u] = 1u;
    decisionDispatch[decisionDispatchOffset + dispatchWord + 2u] = 1u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord] = 0u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord + 1u] = 1u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord + 2u] = 1u;
  }
  if (index != 0u) { return; }
  approximation[approximationOffset] = 1u;

  let rate = settings[settingsOffset + RATE_PARAMETER];
  let maximumTimeStep = settings[settingsOffset + MAXIMUM_TIME_STEP_PARAMETER];
  let courantFactor = settings[settingsOffset + COURANT_PARAMETER];
  let tolerance = settings[settingsOffset + TOLERANCE_PARAMETER];
  let rateMagnitude = magnitudeBits(rate);
  let toleranceBits = bitcast<u32>(tolerance);
  let invalidControls = !isFiniteValue(rate) ||
    (rateMagnitude != 0u && rateMagnitude < MINIMUM_NORMAL_BITS) ||
    !isFiniteValue(maximumTimeStep) || maximumTimeStep < MINIMUM_NORMAL ||
    !isFiniteValue(courantFactor) || courantFactor < MINIMUM_NORMAL || courantFactor > 1.0 ||
    !isFiniteValue(tolerance) || (toleranceBits > 0x80000000u);

  var usable = maximumCode[maximumCodeOffset] == 0u && !invalidControls;
  var duration = 0.0;
  if (usable) {
    let speed = abs(rate);
    duration = maximumTimeStep;
    if (speed > 1.0) {
      duration = min(maximumTimeStep, courantFactor / speed);
    } else if (speed * maximumTimeStep > courantFactor) {
      // Here the product cannot overflow, and the quotient is below maximumTimeStep.
      duration = courantFactor / speed;
    }
    usable = duration >= MINIMUM_NORMAL;
  }
  control[controlOffset + ACCEPTED_COUNT] = 0u;
  control[controlOffset + REJECTED_COUNT] = 0u;
  control[controlOffset + RETRY_COUNT] = 0u;
  control[controlOffset + RETRY_LIMIT_REACHED] = 0u;
  control[controlOffset + VALIDITY] = u32(usable);
  control[controlOffset + TIME_STEP] = bitcast<u32>(duration);
  control[controlOffset + CFL_CAP] = bitcast<u32>(duration);

  // Initialize Y and Z even for inactive records. Disarming only changes their X words.
  ${arm}
  if (!usable || MAXIMUM_ITERATIONS == 0u) { ${disarm} }`;
}

export const TIME_STEP_SAVE_WGSL = /* wgsl */ `
  snapshot[snapshotOffset + index] = values[valuesOffset + index];`;

export const TIME_STEP_RESTORE_WGSL = /* wgsl */ `
  values[valuesOffset + index] = snapshot[snapshotOffset + index];`;

export const TIME_STEP_TRIAL_DECLARATIONS = /* wgsl */ `
${TIME_STEP_NUMERICS_WGSL}
override ATTEMPT_INDEX: u32;

fn getUpwindIndex(cell: u32, forward: bool) -> u32 {
  if (forward) {
    // The added cell count avoids underflow at the periodic seam.
    return (cell + INVOCATION_COUNT - 1u) % INVOCATION_COUNT;
  }
  return (cell + 1u) % INVOCATION_COUNT;
}

fn advect(center: f32, upwind: f32, fraction: f32) -> f32 {
  // Convex weighting avoids subtracting two large values of opposite sign.
  return (1.0 - fraction) * center + fraction * upwind;
}

fn getScaledDifference(first: f32, second: f32, weight: f32) -> f32 {
  if ((first < 0.0) != (second < 0.0)) {
    // Scaling first prevents an overflow when subtracting opposite-sign field extremes.
    return weight * first - weight * second;
  }
  return weight * (first - second);
}
`;

export const TIME_STEP_TRIAL_WGSL = /* wgsl */ `
  if (index == 0u) {
    decisionDispatch[decisionDispatchOffset + ATTEMPT_INDEX * DISPATCH_WORD_COUNT] = 1u;
  }
  let rate = settings[settingsOffset + RATE_PARAMETER];
  let duration = bitcast<f32>(control[controlOffset + TIME_STEP]);
  let courantFactor = settings[settingsOffset + COURANT_PARAMETER];
  let fraction = min(courantFactor, abs(rate) * duration);
  let halfFraction = 0.5 * fraction;
  if (magnitudeBits(rate) != 0u && magnitudeBits(halfFraction) < MINIMUM_NORMAL_BITS) {
    // An underflowed coefficient can erase transport that is representable in the field units.
    codes[codesOffset + index] = UNUSABLE_COURANT_CODE;
    return;
  }
  let centerBits = snapshot[snapshotOffset + index];
  let center = bitcast<f32>(centerBits);
  let upwindIndex = getUpwindIndex(index, rate >= 0.0);
  let upwind = bitcast<f32>(snapshot[snapshotOffset + upwindIndex]);
  let secondUpwindIndex = getUpwindIndex(upwindIndex, rate >= 0.0);
  let secondUpwind = bitcast<f32>(snapshot[snapshotOffset + secondUpwindIndex]);
  if (halfFraction == 0.0 || (center == upwind && center == secondUpwind)) {
    values[valuesOffset + index] = centerBits;
    codes[codesOffset + index] = 0u;
    return;
  }

  // Algebraically U(h)^2 - U(2h) is h^2 times the second upwind difference.
  // Use the snapshot differences before rounding the candidate field.
  let firstDifference = getScaledDifference(center, upwind, halfFraction);
  let secondDifference = getScaledDifference(upwind, secondUpwind, halfFraction);
  let errorValue = abs(getScaledDifference(firstDifference, secondDifference, halfFraction));
  let firstHalf = advect(center, upwind, halfFraction);
  let upwindHalf = advect(upwind, secondUpwind, halfFraction);
  let fineValue = advect(firstHalf, upwindHalf, halfFraction);
  let usable = isFiniteValue(fineValue) && isFiniteValue(errorValue);
  // Unsigned ordering matches finite nonnegative float32 ordering. The sentinel always rejects.
  codes[codesOffset + index] = select(NONFINITE_TRIAL_CODE, magnitudeBits(errorValue), usable);
  values[valuesOffset + index] = bitcast<u32>(fineValue);`;

export function getTimeStepDecide(disarm: string): string {
  return /* wgsl */ `
  let duration = bitcast<f32>(control[controlOffset + TIME_STEP]);
  let acceptedCount = control[controlOffset + ACCEPTED_COUNT];
  let toleranceCode = magnitudeBits(settings[settingsOffset + TOLERANCE_PARAMETER]);
  let trialCode = maximumCode[maximumCodeOffset];
  if (trialCode <= toleranceCode) {
    acceptedTimeSteps[acceptedTimeStepsOffset + acceptedCount] = duration;
    control[controlOffset + ACCEPTED_COUNT] = acceptedCount + 1u;
    control[controlOffset + RETRY_COUNT] = 0u;
    let cap = bitcast<f32>(control[controlOffset + CFL_CAP]);
    var nextDuration = cap;
    if (duration < 0.5 * cap) { nextDuration = 2.0 * duration; }
    control[controlOffset + TIME_STEP] = bitcast<u32>(nextDuration);
    if (acceptedCount + 1u == MAXIMUM_STEPS) { ${disarm} }
    return;
  }

  let rejectedCount = control[controlOffset + REJECTED_COUNT] + 1u;
  control[controlOffset + REJECTED_COUNT] = rejectedCount;
  // Only the current slot is armed, even when this rejection disarms all future trials.
  let rollbackWord = rollbackDispatchOffset + ATTEMPT_INDEX * DISPATCH_WORD_COUNT;
  let cellWord = dispatchOffset + CELL_WORKGROUP_X;
  rollbackDispatch[rollbackWord] = dispatch[cellWord];
  rollbackDispatch[rollbackWord + 1u] = dispatch[cellWord + 1u];
  rollbackDispatch[rollbackWord + 2u] = dispatch[cellWord + 2u];
  let retryCount = control[controlOffset + RETRY_COUNT];
  if (trialCode == UNUSABLE_COURANT_CODE) {
    control[controlOffset + VALIDITY] = 0u;
    ${disarm}
  } else if (retryCount == MAXIMUM_RETRIES) {
    control[controlOffset + RETRY_LIMIT_REACHED] = 1u;
    ${disarm}
  } else if (acceptedCount + rejectedCount == MAXIMUM_ITERATIONS) {
    ${disarm}
  } else {
    let nextDuration = 0.5 * duration;
    if (nextDuration < MINIMUM_NORMAL) {
      control[controlOffset + VALIDITY] = 0u;
      ${disarm}
    } else {
      control[controlOffset + RETRY_COUNT] = retryCount + 1u;
      control[controlOffset + TIME_STEP] = bitcast<u32>(nextDuration);
    }
  }`;
}

export const TIME_STEP_PUBLISH_WGSL = /* wgsl */ `
  let accepted = control[controlOffset + ACCEPTED_COUNT];
  let rejected = control[controlOffset + REJECTED_COUNT];
  let attempted = accepted + rejected;
  let usable = control[controlOffset + VALIDITY];
  let retriesExhausted = control[controlOffset + RETRY_LIMIT_REACHED];
  let finished = usable != 0u && accepted == MAXIMUM_STEPS;
  stepCount[stepCountOffset] = accepted;
  rejectionCount[rejectionCountOffset] = rejected;
  iterationCount[iterationCountOffset] = attempted;
  converged[convergedOffset] = u32(finished);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!finished && attempted == MAXIMUM_ITERATIONS);
  retryLimitReached[retryLimitReachedOffset] = retriesExhausted;
  validity[validityOffset] = usable;`;
