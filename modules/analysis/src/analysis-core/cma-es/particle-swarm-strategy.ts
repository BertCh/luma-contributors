// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhiloxUnitFloat} from '../kernels/philox-random';
import type {EnsembleCMAESConfiguration} from './ensemble-cma-es-parameters';
import {ENSEMBLE_SEARCH_DRAWS, getEnsembleSearchRandomWords} from './ensemble-search-random';

const ACCELERATION = 2.05;
const TOTAL_ACCELERATION = 2 * ACCELERATION;
const CONSTRICTION =
  2 / (TOTAL_ACCELERATION - 2 + Math.sqrt(TOTAL_ACCELERATION * (TOTAL_ACCELERATION - 4)));

/** Global-best particle swarm with Clerc–Kennedy type 1 constriction (2002, section IV.A). */
export function createParticleSwarmStrategy(configuration: EnsembleCMAESConfiguration) {
  const {initialParameters, initialStepSize, populationSize, seed} = configuration;
  const parameterCount = initialParameters.length;
  const positions = new Float32Array(populationSize * parameterCount);
  const velocities = new Float64Array(positions.length);
  const bestPositions = new Float32Array(positions.length);
  const bestScores = new Float32Array(populationSize).fill(Infinity);

  function sample(iterationIndex: number): Float32Array {
    if (iterationIndex === 0) {
      for (let index = 0; index < positions.length; index++) {
        const [positionWord, velocityWord] = getEnsembleSearchRandomWords(
          seed,
          0,
          index,
          ENSEMBLE_SEARCH_DRAWS.swarmInitialization
        );
        positions[index] =
          initialParameters[index % parameterCount] +
          initialStepSize * (2 * getPhiloxUnitFloat(positionWord) - 1);
        velocities[index] = initialStepSize * (2 * getPhiloxUnitFloat(velocityWord) - 1);
      }
    }
    return positions;
  }

  function update(
    ranked: readonly number[],
    scores: Readonly<Float32Array>,
    bestParameters: Float32Array | undefined,
    iterationIndex: number
  ): void {
    for (const candidate of ranked) {
      if (scores[candidate] < bestScores[candidate]) {
        bestScores[candidate] = scores[candidate];
        const offset = candidate * parameterCount;
        bestPositions.set(positions.subarray(offset, offset + parameterCount), offset);
      }
    }

    // Use personal and global bests from the entire finished batch before moving any particle.
    for (let candidate = 0; candidate < populationSize; candidate++) {
      const offset = candidate * parameterCount;
      for (let parameter = 0; parameter < parameterCount; parameter++) {
        const index = offset + parameter;
        const position = positions[index];
        const [personalWord, globalWord] = getEnsembleSearchRandomWords(
          seed,
          iterationIndex,
          index,
          ENSEMBLE_SEARCH_DRAWS.swarmMotion
        );
        const personal =
          bestScores[candidate] < Infinity
            ? getPhiloxUnitFloat(personalWord) * (bestPositions[index] - position)
            : 0;
        const global = bestParameters
          ? getPhiloxUnitFloat(globalWord) * (bestParameters[parameter] - position)
          : 0;
        velocities[index] = CONSTRICTION * (velocities[index] + ACCELERATION * (personal + global));
        positions[index] = position + velocities[index];
      }
    }
  }

  return {sample, update};
}
