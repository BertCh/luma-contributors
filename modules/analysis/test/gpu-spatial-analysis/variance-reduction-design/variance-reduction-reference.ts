// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MATERN_3_2_RANGE_FACTOR,
  MATERN_5_2_RANGE_FACTOR
} from '../../../src/dataframe-analysis/pair-statistics/variogram-model';

type Point = readonly [number, number];

export type VarianceDesign = {
  observations: readonly Point[];
  candidates: readonly Point[];
  targets: readonly Point[];
  model?: 'spherical' | 'exponential' | 'gaussian' | 'matern-3/2' | 'matern-5/2';
  range: number;
  sill: number;
  nugget: number;
  measurementErrorVariance?: number;
  maximumIterations: number;
};

function samePosition(first: Point, second: Point): boolean {
  return first[0] === second[0] && first[1] === second[1];
}

function getCorrelation(model: NonNullable<VarianceDesign['model']>, lag: number): number {
  switch (model) {
    case 'spherical':
      return lag >= 1 ? 0 : 1 - 1.5 * lag + 0.5 * lag ** 3;
    case 'exponential':
      return Math.exp(-3 * lag);
    case 'gaussian':
      return Math.exp(-3 * lag ** 2);
    case 'matern-3/2': {
      const argument = MATERN_3_2_RANGE_FACTOR * lag;
      return (1 + argument) * Math.exp(-argument);
    }
    case 'matern-5/2': {
      const argument = MATERN_5_2_RANGE_FACTOR * lag;
      return (1 + argument + argument ** 2 / 3) * Math.exp(-argument);
    }
  }
}

/**
 * Independent float64 oracle. Factor the full augmented system afresh for each candidate.
 * In the triangular target solve, the squared final component is the predictive variance
 * removed by just that candidate. Summing that component avoids subtracting large totals.
 */
export function refactorVarianceDesign({
  observations,
  candidates,
  targets,
  model = 'gaussian',
  range,
  sill,
  nugget,
  measurementErrorVariance = 0,
  maximumIterations
}: VarianceDesign) {
  function covariance(first: Point, second: Point): number {
    const lag = Math.hypot(first[0] - second[0], first[1] - second[1]) / range;
    return sill * getCorrelation(model, lag) + (samePosition(first, second) ? nugget : 0);
  }

  function candidateGain(sites: readonly Point[], candidate: Point): number {
    const augmented = [...sites, candidate];
    const factor = augmented.map(() => new Float64Array(augmented.length));
    for (let row = 0; row < augmented.length; row++) {
      for (let column = 0; column <= row; column++) {
        let entry =
          covariance(augmented[row], augmented[column]) +
          (row === column ? measurementErrorVariance : 0);
        for (let index = 0; index < column; index++) {
          entry -= factor[row][index] * factor[column][index];
        }
        if (row === column && entry <= 0)
          throw new Error('Oracle observation covariance is singular');
        factor[row][column] = row === column ? Math.sqrt(entry) : entry / factor[column][column];
      }
    }

    let sum = 0;
    for (const position of targets) {
      if (measurementErrorVariance === 0 && sites.some(site => samePosition(position, site)))
        continue;
      const transformed = new Float64Array(augmented.length);
      for (let row = 0; row < augmented.length; row++) {
        let entry = covariance(position, augmented[row]);
        let operandMagnitude = Math.abs(entry);
        for (let column = 0; column < row; column++) {
          const adjustment = factor[row][column] * transformed[column];
          entry -= adjustment;
          operandMagnitude += Math.abs(adjustment);
        }
        // The last projection is the gain term. Screen a cancellation residual at
        // the scale of its own operands before squaring it.
        const roundingError = (row + 3) * Number.EPSILON * operandMagnitude;
        transformed[row] =
          row === sites.length && Math.abs(entry) <= roundingError ? 0 : entry / factor[row][row];
      }
      sum += transformed[sites.length] ** 2;
    }
    return sum;
  }

  const sites = [...observations];
  const selectedRows: number[] = [];
  const selectedGains: number[] = [];
  function score(): number[] {
    return candidates.map((position, row) => {
      if (
        selectedRows.includes(row) ||
        (measurementErrorVariance === 0 && sites.some(site => samePosition(position, site)))
      ) {
        return 0;
      }
      return candidateGain(sites, position);
    });
  }
  let gains = score();
  const initialGains = gains;
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const best = Math.max(...gains);
    if (best === 0) break;
    const row = gains.indexOf(best);
    selectedRows.push(row);
    selectedGains.push(best);
    sites.push(candidates[row]);
    gains = score();
  }
  return {initialGains, selectedRows, selectedGains, converged: gains.every(gain => gain === 0)};
}

export const DUPLICATE_DESIGN = {
  observations: [
    [0, 0],
    [0, 1]
  ],
  candidates: [
    [0, 0],
    [1, 0],
    [1, 0],
    [2.5, 0],
    [20, 20]
  ],
  targets: [
    [1, 0],
    [1, 0.25],
    [1.125, 0],
    [2.5, 0],
    [2.25, 0.125]
  ],
  range: 1.5,
  sill: 1.25,
  nugget: 0,
  maximumIterations: 3
} as const satisfies VarianceDesign;

export const NEAR_DUPLICATE_DESIGN = {
  ...DUPLICATE_DESIGN,
  candidates: [
    [0, 0],
    [1, 0],
    [0.875, 0],
    [2.5, 0],
    [20, 20]
  ],
  maximumIterations: 2
} as const satisfies VarianceDesign;

// One observation and one latent target. One noisy measurement leaves residual uncertainty,
// even at its own site. A second independent measurement of the same place helps further.
export const NOISY_DESIGN = {
  observations: [[0, 0]],
  candidates: [
    [0, 0],
    [0, 0],
    [20, 20]
  ],
  targets: [[0, 0]],
  range: 1,
  sill: 1,
  nugget: 0,
  measurementErrorVariance: 1,
  maximumIterations: 2
} as const satisfies VarianceDesign;

export const SMALL_PIVOT_DESIGN = {
  observations: [[0, 0]],
  candidates: [[2 ** -12, 0]],
  targets: [[0.5, 0]],
  range: 1,
  sill: 1,
  nugget: 0,
  maximumIterations: 1
} as const satisfies VarianceDesign;

export const KNOWN_TARGET_DESIGN = {
  observations: [
    [-(2 ** -20) / 3, 0],
    [2 ** -20 / 3, 0]
  ],
  candidates: [[0, 0.25]],
  targets: [[-(2 ** -20) / 3, 0]],
  model: 'spherical',
  range: 1,
  sill: 1,
  nugget: 0,
  maximumIterations: 1
} as const satisfies VarianceDesign;

export const LARGE_NOISE_DESIGN = {
  observations: [],
  candidates: [[0, 0]],
  targets: [[0, 0]],
  range: 1,
  sill: 1e15,
  nugget: 0,
  measurementErrorVariance: 1e38,
  maximumIterations: 1
} as const satisfies VarianceDesign;

export const LARGE_SILL_TAIL_DESIGN = {
  observations: [],
  candidates: [[3, 0]],
  targets: [[0, 0]],
  range: 1,
  sill: 1e25,
  nugget: 0,
  maximumIterations: 1
} as const satisfies VarianceDesign;
