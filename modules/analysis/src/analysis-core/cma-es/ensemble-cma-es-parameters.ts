// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateOption,
  validateRequirement
} from '../kernels/gpu-contributor-utils';

export const ENSEMBLE_CMA_ES_ID = 'ensemble-cma-es';
export const ENSEMBLE_CMA_ES_BATCH_ID = 'ensemble-cma-es-batch';

// The dense covariance eigensolve is cubic in this dimension.
export const MAXIMUM_ENSEMBLE_PARAMETER_COUNT = 100;
// Bound the dense sampling/recombination work and the bytes uploaded per generation.
export const MAXIMUM_ENSEMBLE_POPULATION_SIZE = 256;
// Bound the total number of model submissions and readbacks per run.
export const MAXIMUM_ENSEMBLE_ITERATIONS = 4096;

const STRATEGIES = ['cma-es', 'particle-swarm'] as const;
const MINIMUM_POSITIVE_FLOAT32 = 2 ** -149;

export type GPUEnsembleCMAESOptions = {
  /** Initial distribution mean or swarm center. The length is the parameter count. */
  readonly initialParameters: ArrayLike<number>;
  /** CMA-ES initial standard deviation or swarm initial position and velocity scale. */
  readonly initialStepSize: number;
  readonly populationSize: number;
  /** Number of forward batches allowed, including the first. Zero evaluates nothing. */
  readonly maximumIterations: number;
  /** Unsigned 32-bit root seed for sampling and the common forward-model seeds. */
  readonly seed: number;
  /** Defaults to 'cma-es'. */
  readonly strategy?: 'cma-es' | 'particle-swarm';
  /** Stop after a batch produces a finite score at or below this threshold, when supplied. */
  readonly targetScore?: number;
};

export type GPUEnsembleCMAESOutput = {
  /** Best evaluated candidate; capacity at least initialParameters.length. Only that prefix is written. */
  readonly parameters: Float32Array;
  /** One scalar with the best finite score, or NaN when no candidate succeeded. */
  readonly score: Float32Array;
};

export type GPUEnsembleCMAESStatus = {
  /** 1 when parameters and score describe a successfully evaluated candidate. */
  readonly validity: 0 | 1;
  readonly iterationCount: number;
  /** 1 when targetScore was reached. This does not certify a global minimum. */
  readonly converged: 0 | 1;
  readonly iterationLimitReached: 0 | 1;
  /** Number of NaN or infinite scores received over all completed batches. */
  readonly invalidCount: number;
  /** 1 when sampling breaks down or any sampled parameter would be nonfinite in float32. */
  readonly numericalFailure: 0 | 1;
  /** A bounded stochastic search supplies an approximate minimum. */
  readonly approximation: 1;
};

export type EnsembleCMAESConfiguration = Omit<
  GPUEnsembleCMAESOptions,
  'initialParameters' | 'strategy'
> & {
  readonly initialParameters: Float64Array;
  readonly strategy: NonNullable<GPUEnsembleCMAESOptions['strategy']>;
};

export function resolveEnsembleCMAESConfiguration(
  options: GPUEnsembleCMAESOptions
): EnsembleCMAESConfiguration {
  const {
    initialParameters,
    initialStepSize,
    populationSize,
    maximumIterations,
    seed,
    strategy = 'cma-es',
    targetScore
  } = captureConstructionFields(options, [
    'initialParameters',
    'initialStepSize',
    'populationSize',
    'maximumIterations',
    'seed',
    'strategy',
    'targetScore'
  ]);
  const parameterCount = initialParameters?.length ?? 0;
  validateCapacity(
    ENSEMBLE_CMA_ES_ID,
    'initialParameters.length',
    parameterCount,
    1,
    MAXIMUM_ENSEMBLE_PARAMETER_COUNT
  );
  validateFiniteNumber(
    ENSEMBLE_CMA_ES_ID,
    'initialStepSize',
    initialStepSize,
    MINIMUM_POSITIVE_FLOAT32
  );
  validateCapacity(
    ENSEMBLE_CMA_ES_ID,
    'populationSize',
    populationSize,
    2,
    MAXIMUM_ENSEMBLE_POPULATION_SIZE
  );
  validateCapacity(
    ENSEMBLE_CMA_ES_ID,
    'maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_ENSEMBLE_ITERATIONS
  );
  validateCapacity(ENSEMBLE_CMA_ES_ID, 'seed', seed, 0, 0xffffffff);
  validateOption(ENSEMBLE_CMA_ES_ID, 'strategy', strategy, STRATEGIES);
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    targetScore === undefined || Number.isFinite(targetScore),
    'targetScore must be finite when supplied'
  );

  const location = new Float64Array(parameterCount);
  for (let parameter = 0; parameter < parameterCount; parameter++) {
    const value = initialParameters[parameter];
    validateFiniteNumber(ENSEMBLE_CMA_ES_ID, `initialParameters[${parameter}]`, value);
    location[parameter] = value;
  }
  return {
    initialParameters: location,
    initialStepSize,
    populationSize,
    maximumIterations,
    seed,
    strategy,
    targetScore
  };
}

export function captureEnsembleCMAESOutput(
  output: GPUEnsembleCMAESOutput,
  parameterCount: number
): GPUEnsembleCMAESOutput {
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    Boolean(output),
    'output must supply parameters and score'
  );
  const captured = captureConstructionFields(output, ['parameters', 'score']);
  const {parameters, score} = captured;
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    parameters instanceof Float32Array && parameters.length >= parameterCount,
    `output.parameters must be a Float32Array of at least ${parameterCount} elements`
  );
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    score instanceof Float32Array && score.length === 1,
    'output.score must be a Float32Array of exactly one element'
  );
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    parameters.buffer !== score.buffer ||
      parameters.byteOffset + parameters.byteLength <= score.byteOffset ||
      score.byteOffset + score.byteLength <= parameters.byteOffset,
    'output.parameters and output.score must be disjoint'
  );
  return captured;
}
