// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../kernels/gpu-contributor-utils';

export const MULTILEVEL_MONTE_CARLO_ID = 'multilevel-monte-carlo';
export const MULTILEVEL_MONTE_CARLO_OPERATION = 'GPUMultilevelMonteCarlo';

/** Keeps the allocation solve small and makes its work independent of sample capacity. */
export const MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT = 8;
/** Bounds the dispatch, partial-moment storage and total model evaluations per term and phase. */
export const MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT = 262144;
export const MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE = 64;
/** Two disjoint scenario IDs per estimator term, one for each phase. */
export const MAXIMUM_MULTILEVEL_MONTE_CARLO_SCENARIO_OFFSET =
  0xffffffff - (2 * MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT - 1);
// Restrict extreme scales that could overflow allocation weights or lose all precision in f32.
export const MINIMUM_MULTILEVEL_MONTE_CARLO_COST = Math.fround(1e-12);
export const MAXIMUM_MULTILEVEL_MONTE_CARLO_COST = Math.fround(1e12);
export const MINIMUM_MULTILEVEL_MONTE_CARLO_MSE = Math.fround(1e-20);
export const MAXIMUM_MULTILEVEL_MONTE_CARLO_MSE = Math.fround(1e20);

export const MONTE_CARLO_PARAMETER_WORD = {
  seed: 0,
  scenarioOffset: 1,
  targetMSE: 2,
  coarseMean: 3,
  costs: 4
} as const;

export type GPUMultilevelMonteCarloParameterOptions = {
  readonly seed: number;
  /** First scenario address in the shared counter stream. Defaults to zero. */
  readonly scenarioOffset?: number;
  /** Requested sampling MSE relative to the expectation of the finest supplied model. */
  readonly targetMSE: number;
  /** Positive costs of one forward evaluation, ordered from coarsest to finest. */
  readonly costs: readonly number[];
  /** Exact expectation of the coarse model. Required for the control-variate method. */
  readonly coarseMean?: number;
};

/** Packs the seed and scalar settings for a `GPUParameterBuffer<'uint32'>`. */
export function getGPUMultilevelMonteCarloParameterValues(
  options: GPUMultilevelMonteCarloParameterOptions
): Uint32Array {
  const id = MULTILEVEL_MONTE_CARLO_ID;
  const {
    seed,
    scenarioOffset = 0,
    targetMSE,
    costs,
    coarseMean
  } = captureConstructionFields(options, [
    'seed',
    'scenarioOffset',
    'targetMSE',
    'costs',
    'coarseMean'
  ]);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateCapacity(
    id,
    'scenarioOffset',
    scenarioOffset,
    0,
    MAXIMUM_MULTILEVEL_MONTE_CARLO_SCENARIO_OFFSET
  );
  validateFiniteNumber(
    id,
    'targetMSE',
    targetMSE,
    MINIMUM_MULTILEVEL_MONTE_CARLO_MSE,
    MAXIMUM_MULTILEVEL_MONTE_CARLO_MSE
  );
  validateRequirement(id, Array.isArray(costs), 'costs must be an array with 1 to 8 model costs');
  validateCapacity(id, 'costs.length', costs.length, 1, MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT);
  if (coarseMean !== undefined) validateFiniteNumber(id, 'coarseMean', coarseMean);
  const words = new Uint32Array(MONTE_CARLO_PARAMETER_WORD.costs + costs.length);
  const scalars = new Float32Array(words.buffer);
  words[MONTE_CARLO_PARAMETER_WORD.seed] = seed;
  words[MONTE_CARLO_PARAMETER_WORD.scenarioOffset] = scenarioOffset;
  scalars[MONTE_CARLO_PARAMETER_WORD.targetMSE] = targetMSE;
  scalars[MONTE_CARLO_PARAMETER_WORD.coarseMean] = coarseMean ?? NaN;
  for (let levelIndex = 0; levelIndex < costs.length; levelIndex++) {
    const cost = costs[levelIndex];
    validateFiniteNumber(
      id,
      `costs[${levelIndex}]`,
      cost,
      MINIMUM_MULTILEVEL_MONTE_CARLO_COST,
      MAXIMUM_MULTILEVEL_MONTE_CARLO_COST
    );
    scalars[MONTE_CARLO_PARAMETER_WORD.costs + levelIndex] = cost;
  }
  return words;
}

/** One pass evaluates samples; subsequent passes reduce one group of up to 64 partials per row. */
export function getMultilevelMonteCarloPassCount(sampleCount: number): number {
  let passCount = 1;
  for (
    let partialCount = Math.ceil(sampleCount / MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE);
    partialCount > 1;
    partialCount = Math.ceil(partialCount / MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE)
  ) {
    passCount++;
  }
  return passCount;
}

/** At least two disjoint paths are needed in each pilot subset to fit and validate a control. */
export function getMultilevelMonteCarloControlFitCount(pilotSampleCount: number): number {
  return pilotSampleCount < 4 ? 0 : Math.floor(pilotSampleCount / 2);
}
