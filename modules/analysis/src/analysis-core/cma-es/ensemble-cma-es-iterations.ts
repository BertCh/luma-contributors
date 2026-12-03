// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCMAESStrategy} from './cma-es-strategy';
import type {
  EnsembleCMAESConfiguration,
  GPUEnsembleCMAESOutput,
  GPUEnsembleCMAESStatus
} from './ensemble-cma-es-parameters';
import {ENSEMBLE_SEARCH_DRAWS, getEnsembleSearchRandomWords} from './ensemble-search-random';
import {createParticleSwarmStrategy} from './particle-swarm-strategy';

type EnsembleBatch = {
  readonly parameters: Float32Array;
  readonly seed: number;
  readonly iterationIndex: number;
};

type EnsembleSearchResult = {
  readonly parameters: Float32Array | undefined;
  readonly score: number;
  readonly status: GPUEnsembleCMAESStatus;
};

/** Both execution routes use the exact same distribution, ranking and termination rules. */
export function* iterateEnsembleCMAES(
  configuration: EnsembleCMAESConfiguration
): Generator<EnsembleBatch, EnsembleSearchResult, Readonly<Float32Array>> {
  const strategy =
    configuration.strategy === 'cma-es'
      ? createCMAESStrategy(configuration)
      : createParticleSwarmStrategy(configuration);
  const {initialParameters, maximumIterations, populationSize, seed, targetScore} = configuration;
  const parameterCount = initialParameters.length;
  let bestScore = Infinity;
  let bestParameters: Float32Array | undefined;
  let iterationCount = 0;
  let invalidCount = 0;
  let converged: 0 | 1 = 0;
  let numericalFailure: 0 | 1 = 0;

  while (iterationCount < maximumIterations) {
    const parameters = strategy.sample(iterationCount);
    // The forward adapter receives a complete batch of representable parameter rows.
    if (!parameters || !parameters.every(Number.isFinite)) {
      numericalFailure = 1;
      break;
    }
    const [forwardModelSeed] = getEnsembleSearchRandomWords(
      seed,
      iterationCount,
      0,
      ENSEMBLE_SEARCH_DRAWS.forwardModelSeed
    );
    const scores = yield {parameters, seed: forwardModelSeed, iterationIndex: iterationCount};

    const ranked: number[] = [];
    for (let candidate = 0; candidate < populationSize; candidate++) {
      if (Number.isFinite(scores[candidate])) ranked.push(candidate);
    }
    invalidCount += populationSize - ranked.length;
    ranked.sort((first, second) => scores[first] - scores[second] || first - second);
    const winner = ranked[0];
    if (winner !== undefined && scores[winner] < bestScore) {
      bestScore = scores[winner];
      const offset = winner * parameterCount;
      bestParameters = parameters.slice(offset, offset + parameterCount);
    }
    iterationCount++;
    if (targetScore !== undefined && bestScore <= targetScore) {
      converged = 1;
      break;
    }
    if (iterationCount < maximumIterations) {
      strategy.update(ranked, scores, bestParameters, iterationCount - 1);
    }
  }

  return {
    parameters: bestParameters,
    score: bestParameters ? bestScore : NaN,
    status: {
      validity: bestParameters ? 1 : 0,
      iterationCount,
      converged,
      iterationLimitReached: iterationCount === maximumIterations && !converged ? 1 : 0,
      invalidCount,
      numericalFailure,
      approximation: 1
    }
  };
}

export function publishEnsembleCMAESOutput(
  output: GPUEnsembleCMAESOutput,
  parameterCount: number,
  result: EnsembleSearchResult
): GPUEnsembleCMAESStatus {
  if (result.parameters) output.parameters.set(result.parameters);
  else output.parameters.fill(NaN, 0, parameterCount);
  output.score[0] = result.score;
  return result.status;
}
