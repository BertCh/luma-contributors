// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type PanelErrorFixture = {
  periodCount: number;
  predictorCount: number;
  predictors: Float32Array;
  response: Float32Array;
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
};

export const VARIANCE_COMPONENTS_FIXTURE: PanelErrorFixture = {
  periodCount: 2,
  predictorCount: 1,
  predictors: Float32Array.of(-1, -1, -1, -1, 1, 1, 1, 1),
  // y = 10 + 2*x + m + d*x, with m=(-3,-1,1,3) and d=(1,1,-1,-1).
  response: Float32Array.of(4, 6, 10, 12, 10, 12, 12, 14),
  offsets: Uint32Array.of(0, 1, 2, 3, 4),
  neighbors: Uint32Array.of(1, 0, 3, 2),
  weights: Float32Array.of(1, 1, 1, 1)
};

export const ASYMMETRIC_FIXTURE: PanelErrorFixture = {
  periodCount: 3,
  predictorCount: 2,
  predictors: Float32Array.of(
    -3,
    1,
    0,
    -2,
    2,
    3,
    1,
    -1,
    -1,
    2,
    1,
    0,
    3,
    -1,
    -2,
    1,
    0,
    -1,
    3,
    2,
    -1,
    -2,
    2,
    0
  ),
  response: Float32Array.of(-2, 4, 12, 9, 1, 5, 15, 3, 1, 7, 3, 13),
  offsets: Uint32Array.of(0, 2, 3, 4, 5),
  neighbors: Uint32Array.of(1, 3, 2, 3, 0),
  weights: Float32Array.of(0.75, 0.25, 0.5, 0.75, 0.25)
};

export const TIME_CLUSTER_QUASI_DEMEANING_FIXTURE: PanelErrorFixture = {
  periodCount: 2,
  predictorCount: 1,
  predictors: Float32Array.of(-1, 0, 1, -1, 0, 1),
  response: Float32Array.of(2, -1, 2, 0, -3, 0),
  offsets: Uint32Array.of(0, 1, 2, 3),
  neighbors: Uint32Array.of(1, 2, 0),
  weights: Float32Array.of(1, 1, 1)
};

export const POOLED_FIXTURE: PanelErrorFixture = {
  periodCount: 2,
  predictorCount: 1,
  predictors: Float32Array.of(-0.5, -0.5, 0.5, 0.5),
  response: Float32Array.of(-2, 0, 0, 2),
  offsets: Uint32Array.of(0, 1, 2),
  neighbors: Uint32Array.of(1, 0),
  weights: Float32Array.of(1, 1)
};

export const LAMBDA_SCALE_FIXTURE: PanelErrorFixture = {
  ...ASYMMETRIC_FIXTURE,
  predictors: Float32Array.of(
    -1,
    1,
    -1,
    1,
    -1,
    1,
    -1,
    1,
    0,
    -2,
    0,
    -2,
    0,
    -2,
    0,
    -2,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1
  ),
  // Time contrasts are common across entities. The within error alternates across the CSR edges,
  // yielding a strictly negative likelihood derivative at lambda=0 at the positive-ratio optimum.
  response: Float32Array.of(-4, 1, 1, 6, 2, 5, 7, 10, 2, 3, 7, 8)
};

function makeMatrix(rows: number, columns: number, value: (row: number, column: number) => number) {
  return Array.from({length: rows}, (_, row) =>
    Array.from({length: columns}, (_, column) => value(row, column))
  );
}

function dot(left: readonly number[], right: readonly number[]): number {
  return left.reduce((sum, value, column) => sum + value * right[column], 0);
}

function invert(matrix: number[][]): {inverse: number[][]; logAbsoluteDeterminant: number} {
  const size = matrix.length;
  const augmented = matrix.map((row, index) => [
    ...row,
    ...Array.from({length: size}, (_, column) => Number(index === column))
  ]);
  const rowScales = matrix.map(row => Math.max(...row.map(Math.abs)));
  let logAbsoluteDeterminant = 0;
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let candidate = column + 1; candidate < size; candidate++) {
      if (
        Math.abs(augmented[candidate][column]) / rowScales[candidate] >
        Math.abs(augmented[pivot][column]) / rowScales[pivot]
      ) {
        pivot = candidate;
      }
    }
    [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
    [rowScales[pivot], rowScales[column]] = [rowScales[column], rowScales[pivot]];
    const diagonal = augmented[column][column];
    if (!(Math.abs(diagonal) > 1e-12 * rowScales[column])) {
      throw new Error('singular dense oracle system');
    }
    logAbsoluteDeterminant += Math.log(Math.abs(diagonal));
    augmented[column] = augmented[column].map(value => value / diagonal);
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiple = augmented[row][column];
      augmented[row] = augmented[row].map(
        (value, slot) => value - multiple * augmented[column][slot]
      );
    }
  }
  return {inverse: augmented.map(row => row.slice(size)), logAbsoluteDeterminant};
}

/**
 * Independent float64 oracle. Starting from splm's Anselin–Baltagi model,
 * v_t = A^-1 epsilon_t + mu, Cov(v_t,v_s)/sigma² = [t=s] A^-1 A^-T + ratio I.
 * Materialize all (NT)^2 entries and invert by pivoted elimination. For the plm/Arellano
 * HC0 construction, explicitly build the full panel whitening operator and cluster
 * products of transformed covariate and residual rows, then apply GLS bread.
 * This uses neither the GPU time-block decomposition nor its grid refinement.
 */
export function computePanelErrorProfileOracle(
  fixture: PanelErrorFixture,
  lambda: number,
  varianceRatio: number,
  clusterAxis: 'entity' | 'time' = 'entity'
) {
  const {offsets, weights, neighbors, periodCount, predictorCount, predictors, response} = fixture;
  const entityCount = offsets.length - 1;
  const rowCount = entityCount * periodCount;
  const coefficientCount = predictorCount + 1;
  const spatial = makeMatrix(entityCount, entityCount, (row, column) => Number(row === column));
  for (let entity = 0; entity < entityCount; entity++) {
    for (let slot = offsets[entity]; slot < offsets[entity + 1]; slot++) {
      spatial[entity][neighbors[slot]] -= lambda * weights[slot];
    }
  }
  const {inverse: inverseSpatial} = invert(spatial);
  const covariance = makeMatrix(rowCount, rowCount, (row, column) => {
    const left = row % entityCount;
    const right = column % entityCount;
    const samePeriod = Math.floor(row / entityCount) === Math.floor(column / entityCount);
    return (
      (samePeriod ? dot(inverseSpatial[left], inverseSpatial[right]) : 0) +
      (left === right ? varianceRatio : 0)
    );
  });
  const {inverse: precision, logAbsoluteDeterminant} = invert(covariance);
  const design = makeMatrix(rowCount, coefficientCount, (row, column) =>
    column === 0 ? 1 : predictors[row * predictorCount + column - 1]
  );
  const designColumns = makeMatrix(
    coefficientCount,
    rowCount,
    (column, row) => design[row][column]
  );
  const precisionDesign = makeMatrix(rowCount, coefficientCount, (row, column) =>
    dot(precision[row], designColumns[column])
  );
  const {inverse: bread} = invert(
    makeMatrix(coefficientCount, coefficientCount, (left, right) =>
      design.reduce((sum, row, index) => sum + row[left] * precisionDesign[index][right], 0)
    )
  );
  const rightHandSide = Array.from({length: coefficientCount}, (_, column) =>
    precisionDesign.reduce((sum, row, index) => sum + row[column] * response[index], 0)
  );
  const coefficients = bread.map(row => dot(row, rightHandSide));
  const residuals = design.map((row, index) => response[index] - dot(row, coefficients));
  const precisionResidual = precision.map(row => dot(row, residuals));
  const innovationVariance = dot(residuals, precisionResidual) / rowCount;
  const logLikelihood =
    -0.5 * (rowCount * (1 + Math.log(2 * Math.PI * innovationVariance)) + logAbsoluteDeterminant);
  // Form the full whitening matrix as a period-major block matrix. Every block has
  // (L^-1 A - A) / T and its diagonal blocks have one additional A.
  const lower = makeMatrix(entityCount, entityCount, () => 0);
  const whitenedSpatial = makeMatrix(entityCount, entityCount, () => 0);
  for (let row = 0; row < entityCount; row++) {
    for (let column = 0; column <= row; column++) {
      const meanCovariance =
        Number(row === column) + periodCount * varianceRatio * dot(spatial[row], spatial[column]);
      const value = meanCovariance - dot(lower[row], lower[column]);
      lower[row][column] = row === column ? Math.sqrt(value) : value / lower[column][column];
    }
    for (let column = 0; column < entityCount; column++) {
      let value = spatial[row][column];
      for (let previous = 0; previous < row; previous++) {
        value -= lower[row][previous] * whitenedSpatial[previous][column];
      }
      whitenedSpatial[row][column] = value / lower[row][row];
    }
  }
  const whitening = makeMatrix(rowCount, rowCount, (row, column) => {
    const entityRow = row % entityCount;
    const entityColumn = column % entityCount;
    const diagonalBlock = Math.floor(row / entityCount) === Math.floor(column / entityCount);
    return (
      (diagonalBlock ? spatial[entityRow][entityColumn] : 0) +
      (whitenedSpatial[entityRow][entityColumn] - spatial[entityRow][entityColumn]) / periodCount
    );
  });
  const clusterCount = clusterAxis === 'entity' ? entityCount : periodCount;
  const scores = makeMatrix(clusterCount, coefficientCount, () => 0);
  for (let row = 0; row < rowCount; row++) {
    const cluster = clusterAxis === 'entity' ? row % entityCount : Math.floor(row / entityCount);
    const whitenedResidual = dot(whitening[row], residuals);
    for (let column = 0; column < coefficientCount; column++) {
      scores[cluster][column] += dot(whitening[row], designColumns[column]) * whitenedResidual;
    }
  }
  const influences = scores.map(score => bread.map(row => dot(row, score)));
  const clusteredCovariance = makeMatrix(coefficientCount, coefficientCount, (left, right) =>
    influences.reduce((sum, influence) => sum + influence[left] * influence[right], 0)
  ).flat();
  return {
    coefficients,
    residuals,
    innovationVariance,
    logLikelihood,
    logDeterminant: logAbsoluteDeterminant,
    clusteredCovariance
  };
}
