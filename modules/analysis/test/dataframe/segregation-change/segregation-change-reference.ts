// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import {fillShufflePermutation} from '../../../src/analysis-core/kernels/permutation-shuffle';
import type {GPUSegregationChangeScope} from '../../../src/gpu-spatial-analysis/segregation-change/index';
import {getGPUSegregationLayout} from '../../../src/gpu-spatial-analysis/segregation/segregation-layout';
import {
  computeSegregationOracle,
  type OracleWeights
} from '../../gpu-spatial-analysis/segregation/segregation-oracle';

type DrawOrder = ArrayLike<number> | null;

/** Complete destination-to-source map of one paired exchange. */
export function getPairedOrder(swaps: readonly number[]): DrawOrder {
  if (swaps.some(swap => swap !== 0 && swap !== 1)) return null;
  const unitCount = swaps.length;
  return [
    ...swaps.map((swap, unit) => unit + swap * unitCount),
    ...swaps.map((swap, unit) => unit + (1 - swap) * unitCount)
  ];
}

export function getSeededPairedOrders(
  seed: number,
  unitCount: number,
  replicates: number
): DrawOrder[] {
  return Array.from({length: replicates}, (_, replicate) =>
    getPairedOrder(
      Array.from(
        {length: unitCount},
        (_, unit) =>
          getPhilox4x32(
            [unit, replicate, 0, 0],
            [seed, PHILOX_PURPOSES.segregationPairedExchange.id]
          )[0] & 1
      )
    )
  );
}

/** Replay the shared generator, then score the resulting assignments with the float64 oracle. */
export function getPooledOrders(seed: number, unitCount: number, replicates: number): DrawOrder[] {
  return Array.from({length: replicates}, (_, replicate) => {
    const order = new Uint32Array(2 * unitCount);
    fillShufflePermutation(
      order,
      order.length,
      [seed, 0],
      replicate,
      PHILOX_PURPOSES.permutationShuffle.id
    );
    return order;
  });
}

/** Smooth the original counts into an explicit table before evaluating the aspatial oracle. */
function smoothPopulation(
  counts: readonly number[],
  groupCount: number,
  weights: OracleWeights,
  selfWeight: number
): number[] {
  return counts.map((value, index) => {
    const unit = Math.floor(index / groupCount);
    const member = index % groupCount;
    let sum = value * selfWeight;
    for (let slot = weights.offsets[unit]; slot < weights.offsets[unit + 1]; slot++) {
      const neighbor = weights.neighbors[slot];
      if (neighbor !== unit) sum += weights.weights[slot] * counts[neighbor * groupCount + member];
    }
    return sum;
  });
}

export function computeSegregationChangeReference(props: {
  populations: readonly ArrayLike<number>[];
  groupCount: number;
  scope?: GPUSegregationChangeScope;
  scales?: readonly (OracleWeights | null)[];
  selfWeight?: number;
  atkinsonInequalityAversion?: number;
  spatialForm?: 'environment' | 'smoothed-population';
  orders?: readonly DrawOrder[];
}) {
  const {
    populations,
    groupCount,
    scope = 'global',
    scales = [null],
    selfWeight = 1,
    atkinsonInequalityAversion,
    spatialForm,
    orders = []
  } = props;
  const unitCount = populations[0].length / groupCount;
  const scopeKey = {
    global: 'indices',
    localEnvironment: 'environment',
    localEntropy: 'entropy',
    localDissimilarity: 'dissimilarity',
    localTheil: 'theil'
  } as const;
  const evaluate = (input: ArrayLike<number>) => {
    const counts = Array.from(input);
    const invalid = counts.some(value => !Number.isFinite(value) || value < 0);
    return scales.flatMap(weights => {
      const smoothed = Boolean(weights && spatialForm === 'smoothed-population');
      const result = computeSegregationOracle({
        unitCount,
        groupCount,
        counts:
          weights && smoothed ? smoothPopulation(counts, groupCount, weights, selfWeight) : counts,
        weights: smoothed ? null : weights,
        selfWeight,
        atkinsonB: atkinsonInequalityAversion
      })[scopeKey[scope]];
      return invalid ? result.map(() => NaN) : result;
    });
  };
  const scenarios = populations.map(evaluate);
  const indices = scenarios.flat();
  const valueCount = scenarios[0].length;
  const observed = scenarios[3].map((value, index) => value - scenarios[0][index]);
  const decomposition = observed.flatMap((change, index) => {
    // Traverse both replacement orders, accumulating each factor's marginal contribution.
    const effects = [0, 0];
    for (const order of [
      [0, 1],
      [1, 0]
    ]) {
      let scenario = 0;
      for (const factor of order) {
        const next = scenario + 2 ** factor;
        effects[factor] += (scenarios[next][index] - scenarios[scenario][index]) / 2;
        scenario = next;
      }
    }
    return [change, ...effects, change - effects[0] - effects[1]];
  });
  const pool = [...Array.from(populations[0]), ...Array.from(populations[3])];
  const draws = orders.map(order => {
    if (!order) return new Array<number>(valueCount).fill(NaN);
    const remapped = Array.from(order).flatMap(unit =>
      pool.slice(unit * groupCount, (unit + 1) * groupCount)
    );
    const midpoint = unitCount * groupCount;
    const before = evaluate(remapped.slice(0, midpoint));
    return evaluate(remapped.slice(midpoint)).map((value, index) => value - before[index]);
  });
  const validCount = observed.map(
    (_, index) => draws.filter(draw => Number.isFinite(draw[index])).length
  );
  const extremeCount = observed.map(
    (change, index) =>
      draws.filter(
        draw =>
          Number.isFinite(change) &&
          Number.isFinite(draw[index]) &&
          Math.abs(draw[index]) >= Math.abs(change)
      ).length
  );
  const pValue = observed.map((change, index) =>
    Number.isFinite(change) && validCount[index] === draws.length
      ? (1 + extremeCount[index]) / (1 + draws.length)
      : NaN
  );
  return {
    indices,
    validity: indices.map(value => Number(Number.isFinite(value))),
    decomposition,
    distribution: draws.flat(),
    pValue,
    validCount,
    extremeCount
  };
}

export const BINARY_POPULATIONS = [
  [5, 5, 5, 5, 5, 5],
  [7, 3, 4, 6, 4, 6],
  [6, 4, 4, 6, 5, 5],
  [9, 1, 2, 8, 4, 6]
] as const;

export const PAIRED_SWAPS = [
  [0, 0, 0],
  [1, 1, 1],
  [1, 0, 0],
  [0, 1, 1]
] as const;

export const MULTIGROUP_POPULATIONS = [
  [8, 2, 1, 3, 5, 2, 3, 1, 7, 6, 2, 4],
  [7, 3, 4, 3, 4, 1, 1, 6, 3, 4, 3, 8],
  [2, 8, 3, 7, 1, 3, 3, 5, 8, 6, 7, 2],
  [5, 2, 6, 2, 3, 9, 7, 4, 1, 1, 3, 7]
] as const;

export const DIRECTED_WEIGHTS: OracleWeights = {
  offsets: [0, 1, 3, 4, 5],
  neighbors: [2, 0, 3, 1, 2],
  weights: [0.5, 2, 0.25, 1.5, 0.125]
};

export const BINARY_DISSIMILARITY_COLUMN = getGPUSegregationLayout(2).dissimilarity;
