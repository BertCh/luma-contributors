// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {iterateEnsembleCMAES, publishEnsembleCMAESOutput} from './ensemble-cma-es-iterations';
import {
  ENSEMBLE_CMA_ES_ID,
  captureEnsembleCMAESOutput,
  resolveEnsembleCMAESConfiguration,
  type GPUEnsembleCMAESOptions,
  type GPUEnsembleCMAESOutput,
  type GPUEnsembleCMAESStatus
} from './ensemble-cma-es-parameters';

export type CPUEnsembleCMAESModelContext = {
  readonly parameterCount: number;
  readonly populationSize: number;
  readonly iterationIndex: number;
  readonly parameters: Readonly<Float32Array>;
  readonly seed: number;
  readonly scores: Float32Array;
};

/** Synchronously write one score per candidate. Treat the borrowed parameters as read-only. */
export type CPUEnsembleCMAESModel = (context: CPUEnsembleCMAESModelContext) => void;

/** Run a synchronous model against temporary per-batch score storage. */
export function evaluateEnsembleCMAESModelOnCPU<Context>(
  evaluateModel: (context: Context) => void,
  context: Context
): void {
  const returned: unknown = evaluateModel(context);
  if (typeof (returned as {then?: unknown} | undefined)?.then === 'function') {
    // Observe a later rejection from an async callback after this synchronous call has failed.
    void Promise.resolve(returned).catch(() => {});
    throw new Error(`${ENSEMBLE_CMA_ES_ID} evaluateModel must complete synchronously`);
  }
}

/**
 * Optimize a CPU forward model with the same host search, layouts, limits and status as the GPU form.
 * The callback may leave a failed candidate unwritten or give it any nonfinite score. Its arrays are
 * borrowed for one call and reused. Scores are rounded to float32 at the callback output.
 *
 * What differs from the GPU contributor:
 * - A synchronous callback evaluates the population in place of graph submission and readback.
 * - The caller's CPU/GPU forward-model precision can change the ranks and therefore the trajectory.
 */
export function computeEnsembleCMAESOnCPU(
  options: GPUEnsembleCMAESOptions,
  evaluateModel: CPUEnsembleCMAESModel,
  output: GPUEnsembleCMAESOutput
): GPUEnsembleCMAESStatus {
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    typeof evaluateModel === 'function',
    'evaluateModel must supply a CPU model adapter'
  );
  const configuration = resolveEnsembleCMAESConfiguration(options);
  const {initialParameters, populationSize} = configuration;
  const parameterCount = initialParameters.length;
  const destination = captureEnsembleCMAESOutput(output, parameterCount);
  const search = iterateEnsembleCMAES(configuration);
  const scores = new Float32Array(populationSize);
  let next = search.next();
  while (!next.done) {
    scores.fill(NaN);
    evaluateEnsembleCMAESModelOnCPU(evaluateModel, {
      ...next.value,
      parameterCount,
      populationSize,
      scores
    });
    next = search.next(scores);
  }
  return publishEnsembleCMAESOutput(destination, parameterCount, next.value);
}
