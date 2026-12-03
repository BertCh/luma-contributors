// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAdaptiveTimeStepSettings} from '../../../src/analysis-core/adaptive-time-step/index';

const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type AdaptiveTimeStepOracleInput = GPUAdaptiveTimeStepSettings & {
  values: readonly number[];
  maximumSteps: number;
  maximumIterations: number;
  maximumRetries: number;
};

// The reference scatters donor mass, whereas the GPU gathers a two-neighbor stencil.
function advanceUpwind(values: readonly number[], signedFraction: number): number[] {
  if (signedFraction === 0) return [...values];
  const direction = Math.sign(signedFraction);
  const fraction = Math.abs(signedFraction);
  const updated = Array<number>(values.length).fill(0);
  for (let index = 0; index < values.length; index++) {
    const destination = (index + values.length + direction) % values.length;
    const transported = values[index] * fraction;
    updated[index] += values[index] - transported;
    updated[destination] += transported;
  }
  return updated;
}

/** Replays the uploaded float32 field and rate as two donor-cell steps per accepted duration. */
export function replayAcceptedTimeSteps(
  initialValues: readonly number[],
  cellCrossingRate: number,
  acceptedTimeSteps: readonly number[]
): number[] {
  let values = initialValues.map(Math.fround);
  const packedRate = Math.fround(cellCrossingRate);
  for (const duration of acceptedTimeSteps) {
    const halfFraction = (packedRate * duration) / 2;
    values = advanceUpwind(advanceUpwind(values, halfFraction), halfFraction);
  }
  return values;
}

/** Float64 arithmetic on float32 inputs. Trial arrays are separate from the accepted field. */
export function computeAdaptiveTimeSteps(input: AdaptiveTimeStepOracleInput) {
  const {maximumSteps, maximumIterations, maximumRetries} = input;
  const maximumTimeStep = Math.fround(input.maximumTimeStep);
  const rate = Math.fround(input.cellCrossingRate);
  const courantFactor = Math.fround(input.courantFactor ?? 1);
  const tolerance = Math.fround(input.errorTolerance);
  const speed = Math.abs(rate);
  const cap = Math.min(maximumTimeStep, speed === 0 ? Infinity : courantFactor / speed);
  let values = input.values.map(Math.fround);
  let usable =
    values.every(Number.isFinite) &&
    Number.isFinite(rate) &&
    (speed === 0 || speed >= MINIMUM_NORMAL_FLOAT32) &&
    Number.isFinite(maximumTimeStep) &&
    maximumTimeStep >= MINIMUM_NORMAL_FLOAT32 &&
    courantFactor >= MINIMUM_NORMAL_FLOAT32 &&
    courantFactor <= 1 &&
    Number.isFinite(tolerance) &&
    tolerance >= 0 &&
    cap >= MINIMUM_NORMAL_FLOAT32;
  let duration = cap;
  const accepted: number[] = [];
  let retriesUsed = 0;
  let rejectionCount = 0;
  let iterationCount = 0;
  let retriesExhausted = false;

  while (usable && accepted.length < maximumSteps && iterationCount < maximumIterations) {
    iterationCount++;
    const fraction = Math.sign(rate) * Math.min(courantFactor, speed * duration);
    const encodedHalfFraction = Math.fround(Math.fround(Math.abs(fraction)) / 2);
    if (speed > 0 && encodedHalfFraction < MINIMUM_NORMAL_FLOAT32) {
      rejectionCount++;
      usable = false;
      break;
    }
    const full = advanceUpwind(values, fraction);
    const fine = advanceUpwind(advanceUpwind(values, fraction / 2), fraction / 2);
    const maximumError = fine.reduce(
      (error, value, index) => Math.max(error, Math.abs(value - full[index])),
      0
    );
    if (maximumError <= tolerance) {
      values = fine;
      accepted.push(duration);
      duration = Math.min(cap, 2 * duration);
      retriesUsed = 0;
    } else {
      rejectionCount++;
      if (retriesUsed === maximumRetries) {
        retriesExhausted = true;
        break;
      }
      if (iterationCount < maximumIterations) {
        retriesUsed++;
        duration /= 2;
        usable = duration >= MINIMUM_NORMAL_FLOAT32;
      }
    }
  }

  const stepCount = accepted.length;
  const converged = usable && stepCount === maximumSteps;
  return {
    values,
    acceptedTimeSteps: [...accepted, ...Array<number>(maximumSteps - stepCount).fill(0)],
    status: {
      stepCount,
      rejectionCount,
      iterationCount,
      converged: Number(converged),
      iterationLimitReached: Number(!converged && iterationCount === maximumIterations),
      retryLimitReached: Number(retriesExhausted),
      validity: Number(usable),
      approximation: 1
    }
  };
}
