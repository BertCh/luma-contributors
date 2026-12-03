// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUParetoRankingSettings} from '../../../src/dataframe-analysis/pareto-ranking/index';

export type ParetoRankingFixture = {
  objectives: Float32Array;
  settings: GPUParetoRankingSettings;
  mask?: Uint32Array;
  rawParameters?: Float32Array;
  expected?: Partial<ReturnType<typeof computeParetoRankingOracle>>;
};

export const THREE_FRONTS: ParetoRankingFixture = {
  objectives: Float32Array.of(1, 1, 2, 3, 3, 6, 2, 3, 3, 2, 4, 4, 5, 1, 0, 10, NaN, 100),
  settings: {
    directions: ['minimize', 'maximize'],
    weights: [
      [1, 0],
      [0, 1],
      [1, 1],
      [5, 2],
      [0, 0]
    ]
  },
  mask: Uint32Array.of(2, 1, 1, 1, 1, 1, 1, 0, 1)
};

export const SINGLE_OBJECTIVE: ParetoRankingFixture = {
  objectives: Float32Array.of(4, 0, -0, 4, 0, 7, Infinity, -Infinity, NaN),
  settings: {directions: ['minimize'], weights: [[1], [0]]}
};

export const MISSING_ROW = 0xffffffff;

const MAXIMIZE = 'maximize';

export const WIDE_WEIGHT_RANGE: ParetoRankingFixture = {
  objectives: Float32Array.of(0, 0, 0, 2 ** 100),
  settings: {directions: [MAXIMIZE, MAXIMIZE], weights: [[2 ** 120, 2 ** -80]]},
  expected: {bestRows: [1], bestFraction: [0, 1]}
};

export const CANCELLATION_TIE: ParetoRankingFixture = {
  objectives: Float32Array.of(2 ** 60, 1, -(2 ** 60), 2 ** 60, -(2 ** 60), 1),
  settings: {directions: [MAXIMIZE, MAXIMIZE, MAXIMIZE], weights: [[1, 1, 1]]},
  expected: {bestRows: [0], bestFraction: [1, 0]}
};

export const SUBNORMAL_CHAIN: ParetoRankingFixture = {
  objectives: Float32Array.of(0, 2 ** -149),
  settings: {directions: ['minimize'], weights: [[1]]},
  expected: {rank: [0, 1], dominanceCount: [0, 1]}
};

export function createCrowdingFixture(innerValue: number): ParetoRankingFixture {
  return {
    objectives: Float32Array.from(
      [-16, -innerValue, 0, innerValue, 16].flatMap(value => Array<number>(16).fill(value))
    ),
    settings: {
      directions: Array.from({length: 16}, (_, objective) =>
        objective % 2 === 0 ? 'minimize' : 'maximize'
      ),
      weights: [Array<number>(16).fill(0)]
    }
  };
}

const lastObjective = 8;
export const NINE_OBJECTIVES: ParetoRankingFixture = {
  objectives: Float32Array.from({length: 66 * 9}, (_, index) =>
    index === 65 * 9 + lastObjective ? 1 : 0
  ),
  settings: {
    directions: Array<'minimize'>(9).fill('minimize'),
    weights: [Array<number>(9).fill(1)]
  },
  expected: {
    rank: [...Array<number>(65).fill(0), 1],
    dominanceCount: [...Array<number>(65).fill(0), 65]
  }
};

const REPLAY_VALID: ParetoRankingFixture = {
  objectives: Float32Array.of(1, 0, 0, 2),
  settings: {
    directions: [MAXIMIZE, MAXIMIZE],
    weights: [
      [1, 0],
      [0, 1]
    ]
  },
  expected: {
    bestRows: [0, 1],
    bestFraction: [0.5, 0.5],
    status: {
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      unresolvedCount: 0,
      invalidCount: 0
    }
  }
};
export const PARAMETER_REPLAY: readonly [ParetoRankingFixture, ...ParetoRankingFixture[]] = [
  REPLAY_VALID,
  {
    ...REPLAY_VALID,
    rawParameters: Float32Array.of(-1, -1, NaN, 0, 0, 1),
    expected: {...REPLAY_VALID.expected, bestRows: [MISSING_ROW, 1], bestFraction: [0, 0.5]}
  },
  {
    ...REPLAY_VALID,
    rawParameters: Float32Array.of(-1, 0, 1, 0, 0, 1),
    expected: {
      rank: [MISSING_ROW, MISSING_ROW],
      bestRows: [MISSING_ROW, MISSING_ROW],
      bestFraction: [0, 0],
      status: {
        iterationCount: 0,
        converged: 1,
        iterationLimitReached: 0,
        unresolvedCount: 0,
        invalidCount: 2
      }
    }
  },
  REPLAY_VALID
];

/** Products of two float32 values fit exactly in a float64. Align those products as integers. */
function getProductUnits64(value: number, view: DataView): bigint {
  if (value === 0) return 0n;
  view.setFloat64(0, value);
  const word = view.getBigUint64(0);
  const exponent = Number((word >> 52n) & 0x7ffn) - 1023;
  const significand = (word & 0xfffffffffffffn) | (1n << 52n);
  // BigInt shifts with negative counts shift right. Only zero low bits are lost.
  const units = significand << BigInt(exponent - 52 + 298);
  return word >> 63n ? -units : units;
}

/**
 * Independent definition-based oracle. Each pass finds all rows undominated within the
 * remaining population, equivalent to pymoo NonDominatedSorting on F after negating the
 * maximizing columns. It rescans the survivors instead of updating incoming counts.
 *
 * https://github.com/anyoptimization/pymoo/blob/main/pymoo/util/nds/non_dominated_sorting.py
 * https://www.pymoo.org/algorithms/moo/nsga2.html
 *
 * Crowding is the NSGA-II sum of normalized gaps (pymoo divides the sum by the objective
 * count). We sort ties by input index and compute crowding in float64. Weighted products are
 * exact float64 values accumulated as integers so score ties survive cancellation.
 */
export function computeParetoRankingOracle(
  fixture: ParetoRankingFixture,
  maximumIterations: number
) {
  const {
    objectives,
    mask,
    rawParameters,
    settings: {directions, weights}
  } = fixture;
  const objectiveCount = directions.length;
  const rowCount = objectives.length / objectiveCount;
  const directedSigns = rawParameters
    ? Array.from(rawParameters.subarray(0, objectiveCount))
    : directions.map(direction => (direction === 'minimize' ? 1 : -1));
  const weightsFor = (vector: number) =>
    rawParameters
      ? rawParameters.subarray((vector + 1) * objectiveCount, (vector + 2) * objectiveCount)
      : Float32Array.from(weights[vector]);
  const directedRows = Array.from({length: rowCount}, (_, row) =>
    directedSigns.map(
      (direction, objective) => objectives[row * objectiveCount + objective] * direction
    )
  );
  const validDirections = directedSigns.every(direction => direction === -1 || direction === 1);
  const validity = directedRows.map((values, row) =>
    Number(
      validDirections && (mask === undefined || mask[row] !== 0) && values.every(Number.isFinite)
    )
  );
  const rows = directedRows.map((_, row) => row).filter(row => validity[row] === 1);
  const dominates = (first: number, second: number) => {
    const left = directedRows[first];
    const right = directedRows[second];
    return (
      left.every((value, column) => value <= right[column]) &&
      left.some((value, column) => value < right[column])
    );
  };
  const dominanceCount = validity.map((valid, row) =>
    valid ? rows.filter(other => dominates(other, row)).length : 0
  );
  const rank = Array<number>(rowCount).fill(MISSING_ROW);
  const crowdingDistance = Array<number>(rowCount).fill(NaN);
  let remaining = rows;
  let iterationCount = 0;
  while (iterationCount < maximumIterations && remaining.length > 0) {
    const front = remaining.filter(row => !remaining.some(other => dominates(other, row)));
    for (const row of front) {
      rank[row] = iterationCount;
      crowdingDistance[row] = front.length <= 2 ? Infinity : 0;
    }
    if (front.length > 2) {
      for (let objective = 0; objective < directions.length; objective++) {
        const value = (row: number) => directedRows[row][objective];
        const order = front
          .slice()
          .sort((first, second) => value(first) - value(second) || first - second);
        const span = value(order[order.length - 1]) - value(order[0]);
        if (span === 0) continue;
        crowdingDistance[order[0]] = Infinity;
        crowdingDistance[order[order.length - 1]] = Infinity;
        for (let position = 1; position < order.length - 1; position++) {
          crowdingDistance[order[position]] +=
            (value(order[position + 1]) - value(order[position - 1])) / span;
        }
      }
    }
    remaining = remaining.filter(row => rank[row] === MISSING_ROW);
    iterationCount++;
  }
  const word = new DataView(new ArrayBuffer(8));
  const bestRows = weights.map((_, vector) => {
    const weightVector = weightsFor(vector);
    let winner = MISSING_ROW;
    if (weightVector.some(weight => !Number.isFinite(weight) || weight < 0)) return winner;
    let highestScore: bigint | undefined;
    for (const row of rows) {
      const score = directedRows[row].reduce(
        (total, value, column) => total + getProductUnits64(-weightVector[column] * value, word),
        0n
      );
      if (highestScore === undefined || score > highestScore) {
        winner = row;
        highestScore = score;
      }
    }
    return winner;
  });
  const bestFraction = validity.map(
    (_, row) => bestRows.filter(winner => winner === row).length / weights.length
  );
  return {
    validity,
    dominanceCount,
    rank,
    crowdingDistance,
    bestRows,
    bestFraction,
    status: {
      iterationCount,
      converged: Number(remaining.length === 0),
      iterationLimitReached: Number(remaining.length !== 0),
      unresolvedCount: remaining.length,
      invalidCount: rowCount - rows.length
    }
  };
}
