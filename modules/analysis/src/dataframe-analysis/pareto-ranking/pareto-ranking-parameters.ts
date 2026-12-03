// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Caps the exhaustive pair comparison and the number of possible fronts. */
export const GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT = 1024;
/** Bounds the number of comparisons per pair and of stable sorts for crowding. */
export const GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT = 16;
/** Bounds the packed weight input and the number of simultaneous score comparisons. */
export const GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT = 64;
/** At most one nonempty front per input row. */
export const GPU_PARETO_RANKING_MAXIMUM_ITERATIONS = GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT;
export const GPU_PARETO_RANKING_MISSING_ROW = 0xffffffff;
export const DEFAULT_PARETO_MAXIMUM_ITERATIONS = 64;

export type GPUParetoRankingDirection = 'minimize' | 'maximize';

export type GPUParetoRankingSettings = {
  /** One direction per objective, in input column order. */
  directions: readonly GPUParetoRankingDirection[];
  /** One nonnegative finite float32 weight per objective in every vector. */
  weights: readonly ArrayLike<number>[];
};

/**
 * Packs the per-frame float32 parameter buffer as M directions followed by K × M weights
 * in vector-major order. Directions are +1 for minimize and -1 for maximize. Weights
 * are rounded once to float32 and retain their magnitudes. All-zero vectors are valid.
 */
export function getGPUParetoRankingParameterValues(
  settings: GPUParetoRankingSettings
): Float32Array {
  const operation = 'GPUParetoRanking';
  const {directions, weights} = settings;
  const objectiveCount = directions.length;
  validateCapacity(
    operation,
    'directions length',
    objectiveCount,
    1,
    GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT
  );
  validateCapacity(
    operation,
    'weights length',
    weights.length,
    1,
    GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
  );
  const values = new Float32Array((weights.length + 1) * objectiveCount);
  for (const [objective, direction] of directions.entries()) {
    validateRequirement(
      operation,
      direction === 'minimize' || direction === 'maximize',
      `directions[${objective}] must be minimize or maximize`
    );
    values[objective] = direction === 'minimize' ? 1 : -1;
  }
  for (const [vector, weightVector] of weights.entries()) {
    validateRequirement(
      operation,
      weightVector?.length === objectiveCount,
      `weights[${vector}] must have ${objectiveCount} values`
    );
    const firstWeight = (vector + 1) * objectiveCount;
    for (let objective = 0; objective < objectiveCount; objective++) {
      const weight = weightVector[objective];
      const roundedWeight = typeof weight === 'number' ? Math.fround(weight) : NaN;
      validateRequirement(
        operation,
        weight >= 0 && Number.isFinite(roundedWeight),
        `weights[${vector}][${objective}] must be finite and nonnegative in float32`
      );
      values[firstWeight + objective] = roundedWeight;
    }
  }
  return values;
}
