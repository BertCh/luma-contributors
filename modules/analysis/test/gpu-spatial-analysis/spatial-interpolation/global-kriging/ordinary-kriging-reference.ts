// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KrigingReferenceObservation, KrigingReferencePoint} from './dense-kriging-reference';

type OrdinaryKrigingReferenceInput = {
  positions: readonly KrigingReferencePoint[];
  observations: readonly KrigingReferenceObservation[];
  queries: readonly KrigingReferencePoint[];
  mask?: readonly number[];
  range: number;
  sill: number;
  nugget: number;
};

function solveAugmentedSystem(matrix: readonly number[][], rightHandSide: number[]): Float64Array {
  const system = matrix.map((row, index) => Float64Array.from([...row, rightHandSide[index]]));
  const dimension = system.length;
  for (let column = 0; column < dimension; column++) {
    let pivot = column;
    for (let row = column + 1; row < dimension; row++) {
      if (Math.abs(system[row][column]) > Math.abs(system[pivot][column])) pivot = row;
    }
    if (system[pivot][column] === 0)
      throw new Error('Ordinary kriging oracle requires a nonsingular system');
    [system[column], system[pivot]] = [system[pivot], system[column]];
    for (let row = column + 1; row < dimension; row++) {
      const factor = system[row][column] / system[column][column];
      for (let entry = column; entry <= dimension; entry++) {
        system[row][entry] -= factor * system[column][entry];
      }
    }
  }
  const solution = new Float64Array(dimension);
  for (let row = dimension - 1; row >= 0; row--) {
    let reduced = system[row][dimension];
    for (let column = row + 1; column < dimension; column++) {
      reduced -= system[row][column] * solution[column];
    }
    solution[row] = reduced / system[row][row];
  }
  return solution;
}

/** Float64 oracle. Solve directly for normalized kriging weights in the dense augmented system. */
export function predictDenseOrdinaryKriging(input: OrdinaryKrigingReferenceInput) {
  const {positions, observations, queries, mask, range, sill, nugget} = input;
  const rows = positions.flatMap((point, row) => {
    const observation = observations[row];
    const admitted =
      (mask === undefined || mask[row] !== 0) &&
      point.every(Number.isFinite) &&
      observation.every(Number.isFinite) &&
      observation[1] >= 0;
    return admitted ? [row] : [];
  });
  if (rows.length === 0) return {mean: NaN, predictions: queries.map(() => NaN)};

  function covariance(first: KrigingReferencePoint, second: KrigingReferencePoint): number {
    const separation = Math.hypot(first[0] - second[0], first[1] - second[1]);
    const scaledDistance = separation / range;
    if (scaledDistance >= 1) return 0;
    return (
      sill * (1 - 1.5 * scaledDistance + 0.5 * scaledDistance ** 3) +
      (separation === 0 ? nugget : 0)
    );
  }

  // Solve [A 1; 1' 0] [weights; multiplier] = [query covariance; 1].
  const matrix = rows.map(row => [
    ...rows.map(
      column =>
        covariance(positions[row], positions[column]) + (row === column ? observations[row][1] : 0)
    ),
    1
  ]);
  matrix.push([...rows.map(() => 1), 0]);
  function evaluate(crossCovariances: number[]): number {
    const weights = solveAugmentedSystem(matrix, [...crossCovariances, 1]);
    return rows.reduce(
      (prediction, row, index) => prediction + weights[index] * observations[row][0],
      0
    );
  }
  return {
    mean: evaluate(rows.map(() => 0)),
    predictions: queries.map(query =>
      query.every(Number.isFinite)
        ? evaluate(rows.map(row => covariance(query, positions[row])))
        : NaN
    )
  };
}
