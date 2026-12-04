// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type SphericalModel = {model: 'spherical'; sill: number; range: number; nugget?: number};

/** Enumerate all contiguous partitions of the valid lanes for these small test cases. */
export function projectIndicatorProbabilities(
  thresholds: readonly number[],
  probabilities: readonly number[]
): number[] {
  const validLanes = probabilities.flatMap((probability, lane) =>
    Number.isFinite(probability) ? [lane] : []
  );
  const result = probabilities.map(() => NaN);
  if (!validLanes.length) return result;

  let minimumError = Infinity;
  for (let cuts = 0; cuts < 2 ** (validLanes.length - 1); cuts++) {
    const levels: number[] = [];
    let blockStart = 0;
    for (let laneIndex = 0; laneIndex < validLanes.length; laneIndex++) {
      const last = laneIndex === validLanes.length - 1;
      if (!last && (cuts & (1 << laneIndex)) === 0) continue;
      if (
        !last &&
        Math.fround(thresholds[validLanes[laneIndex]]) ===
          Math.fround(thresholds[validLanes[laneIndex + 1]])
      ) {
        break;
      }
      const block = validLanes.slice(blockStart, laneIndex + 1);
      const mean = block.reduce((sum, lane) => sum + probabilities[lane], 0) / block.length;
      const level = Math.min(1, Math.max(0, mean));
      if (levels.length && level < levels[levels.length - 1]) break;
      levels.push(...block.map(() => level));
      blockStart = laneIndex + 1;
    }
    if (levels.length !== validLanes.length) continue;
    const error = validLanes.reduce(
      (sum, lane, laneIndex) => sum + (levels[laneIndex] - probabilities[lane]) ** 2,
      0
    );
    if (error < minimumError) {
      minimumError = error;
      validLanes.forEach((lane, laneIndex) => {
        result[lane] = levels[laneIndex];
      });
    }
  }
  return result;
}

function semivariance(lag: number, model: SphericalModel): number {
  if (lag === 0) return 0;
  const separation = Math.min(1, lag / model.range);
  return (model.nugget ?? 0) + (model.sill * (3 * separation - separation ** 3)) / 2;
}

/** Binary64 Gauss-Jordan elimination on the augmented system, independent of the GPU LU. */
function solveAugmented(matrix: number[][]): number[] | undefined {
  const size = matrix.length;
  const matrixScale = Math.max(...matrix.flatMap(row => row.slice(0, size).map(Math.abs)));
  const pivotTolerance = Number.EPSILON * size * matrixScale;
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(matrix[row][column]) > Math.abs(matrix[pivotRow][column])) pivotRow = row;
    }
    const pivot = matrix[pivotRow][column];
    if (Math.abs(pivot) <= pivotTolerance) return undefined;
    [matrix[column], matrix[pivotRow]] = [matrix[pivotRow], matrix[column]];
    for (let word = column; word <= size; word++) matrix[column][word] /= pivot;
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiplier = matrix[row][column];
      for (let word = column; word <= size; word++) {
        matrix[row][word] -= multiplier * matrix[column][word];
      }
    }
  }
  return matrix.map(row => row[size]);
}

export type IndicatorKrigingFixture = {
  positions: readonly number[];
  observations: readonly number[];
  queries: readonly number[];
  mask?: readonly number[];
  thresholds: readonly number[];
  covariance: readonly SphericalModel[];
  neighborCount: number;
};

/**
 * Mathematical ordinary kriging in the semivariogram convention with zero measurement error.
 * The GPU's documented subnormal exclusion and float32 solver refusals are tested separately.
 */
export function referenceIndicatorKriging(fixture: IndicatorKrigingFixture) {
  const {neighborCount} = fixture;
  const positions = Float32Array.from(fixture.positions);
  const queries = Float32Array.from(fixture.queries);
  const observations = Array.from(fixture.observations, Math.fround);
  const thresholds = Array.from(fixture.thresholds, Math.fround);
  const mask = fixture.mask && Uint32Array.from(fixture.mask);
  const covariance = fixture.covariance.map(model => {
    const sill = Math.fround(model.sill);
    const nugget = Math.fround(model.nugget ?? 0);
    const totalSill = sill + nugget;
    // Scale the semivariogram equations without changing the ordinary kriging weights.
    return {
      ...model,
      range: Math.fround(model.range),
      sill: sill / totalSill,
      nugget: nugget / totalSill
    };
  });
  const rawProbabilities: number[] = [];
  const values: number[] = [];
  for (let query = 0; query < queries.length; query += 2) {
    const queryX = queries[query];
    const queryY = queries[query + 1];
    const neighbors = observations
      .flatMap((value, sampleRow) => {
        const x = positions[sampleRow * 2];
        const y = positions[sampleRow * 2 + 1];
        const distance = Math.hypot(x - queryX, y - queryY);
        return Number.isFinite(value) &&
          Number.isFinite(distance) &&
          (!mask || mask[sampleRow] !== 0)
          ? [{value, x, y, distance, sampleRow}]
          : [];
      })
      .sort((left, right) => left.distance - right.distance || left.sampleRow - right.sampleRow)
      .slice(0, neighborCount);
    const raw = thresholds.map((threshold, thresholdIndex) => {
      if (!neighbors.length) return NaN;
      const model = covariance[thresholdIndex];
      const matrix = neighbors.map(left => [
        ...neighbors.map(right =>
          semivariance(Math.hypot(left.x - right.x, left.y - right.y), model)
        ),
        1,
        semivariance(left.distance, model)
      ]);
      matrix.push([...neighbors.map(() => 1), 0, 1]);
      const solution = solveAugmented(matrix);
      return solution
        ? neighbors.reduce(
            (prediction, neighbor, index) =>
              prediction + (neighbor.value <= threshold ? solution[index] : 0),
            0
          )
        : NaN;
    });
    rawProbabilities.push(...raw);
    values.push(...projectIndicatorProbabilities(thresholds, raw));
  }
  return {
    rawProbabilities,
    values,
    validity: rawProbabilities.map(value => Number(Number.isFinite(value)))
  };
}
