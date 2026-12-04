// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];

export type PointCloudProblem = {
  sourcePositions: readonly Point[];
  targetPositions: readonly Point[];
  sourceMass: readonly number[];
  targetMass: readonly number[];
  epsilon: number;
};

export const ANALYTIC_LINE_CLOUDS: PointCloudProblem = {
  sourcePositions: [
    [0, 0],
    [2, 0]
  ],
  targetPositions: [
    [1, 0],
    [4, 0]
  ],
  sourceMass: [2, 2],
  targetMass: [3, 3],
  epsilon: 3
};

/** Includes a masked row, both axes, empty partitions, and valid rows after the first tile cycle. */
export function makeRectangularClouds(): PointCloudProblem {
  const targetPositions = Array.from({length: 1027}, (): Point => [NaN, NaN]);
  const targetMass = targetPositions.map(() => 0);
  for (const [index, point, mass] of [
    [0, [0, 0.5], 2],
    [63, [1, 2], 4],
    [64, [3, 1], 1],
    [1023, [3, -1], 5],
    [1024, [0, -2], 1],
    [1026, [2, 1.5], 3]
  ] as const) {
    targetPositions[index] = point;
    targetMass[index] = mass;
  }
  return {
    sourcePositions: [
      [-1, 1],
      [NaN, NaN],
      [2, -1]
    ],
    targetPositions,
    sourceMass: [4, 0, 5],
    targetMass,
    epsilon: 8
  };
}

export function getSquaredDistance(first: Point, second: Point): number {
  return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2;
}

function denseLogSumExp(values: readonly number[]): number {
  const maximum = Math.max(...values);
  if (maximum === -Infinity) return maximum;
  return maximum + Math.log(values.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}

function normalizeMass(mass: readonly number[]): number[] {
  const total = mass.reduce((sum, value) => sum + value, 0);
  return mass.map(value => value / total);
}

/**
 * Dense binary64 oracle for small, usable clouds. Alternately rescales the rows and columns of
 * a materialized log Gibbs matrix to their prescribed masses. Marginals and ground cost are
 * direct sums of its exponentiated entries after the last column normalization.
 */
export function computeDensePointCloudTransport(problem: PointCloudProblem, iterations: number) {
  const sourceMass = normalizeMass(problem.sourceMass);
  const targetMass = normalizeMass(problem.targetMass);
  const costs = problem.sourcePositions.map((first, row) =>
    problem.targetPositions.map((second, column) =>
      sourceMass[row] > 0 && targetMass[column] > 0 ? getSquaredDistance(first, second) : 0
    )
  );
  const logPlan = costs.map((rowCosts, row) =>
    rowCosts.map((cost, column) =>
      sourceMass[row] > 0 && targetMass[column] > 0
        ? Math.log(sourceMass[row]) + Math.log(targetMass[column]) - cost / problem.epsilon
        : -Infinity
    )
  );
  for (let iteration = 0; iteration < iterations; iteration++) {
    for (const [row, values] of logPlan.entries()) {
      if (sourceMass[row] === 0) continue;
      const offset = Math.log(sourceMass[row]) - denseLogSumExp(values);
      for (let column = 0; column < targetMass.length; column++) values[column] += offset;
    }
    for (const [column, mass] of targetMass.entries()) {
      if (mass === 0) continue;
      const offset = Math.log(mass) - denseLogSumExp(logPlan.map(row => row[column]));
      for (const row of logPlan) row[column] += offset;
    }
  }

  const plan = logPlan.map(row => row.map(value => Math.exp(value)));
  const sourceMarginal = plan.map(row => row.reduce((sum, value) => sum + value, 0));
  const targetMarginal = targetMass.map((_, column) =>
    plan.reduce((sum, row) => sum + row[column], 0)
  );
  const sourceError = sourceMarginal.reduce(
    (sum, observed, row) => sum + Math.abs(observed - sourceMass[row]),
    0
  );
  const targetError = targetMarginal.reduce(
    (sum, observed, column) => sum + Math.abs(observed - targetMass[column]),
    0
  );
  const marginalError = Math.max(sourceError, targetError);
  const transportCost = plan.reduce(
    (sum, values, row) =>
      values.reduce((rowSum, mass, column) => rowSum + mass * costs[row][column], sum),
    0
  );
  return {
    plan,
    sourceMass,
    targetMass,
    sourceMarginal,
    targetMarginal,
    marginalError,
    transportCost
  };
}

/** Mass on each diagonal entry for the two equally weighted 1D clouds above. */
export function getAnalyticLineDiagonal(): number {
  // For a doubly-stochastic 2x2 plan of total mass one, both diagonal entries equal d and both
  // off-diagonal entries equal 1/2 - d. The Sinkhorn scalings cancel in the cross-product ratio:
  // (d / (1/2 - d))² = exp((16 + 1 - 1 - 4) / epsilon).
  return 0.5 / (1 + Math.exp(-6 / ANALYTIC_LINE_CLOUDS.epsilon));
}
