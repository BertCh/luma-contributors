// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type BYM2OracleInput = {
  counts: ArrayLike<number>;
  expectedCounts: ArrayLike<number>;
  /** Symmetric conductances as a dense matrix, with zeros on the diagonal. */
  adjacency: readonly (readonly number[])[];
  mixing: number;
  precision: number;
};

/** Solve a general binary64 system with partial pivoting, including the indefinite KKT matrix. */
function solveDenseSystem(matrix: readonly number[][], vector: readonly number[]): number[] {
  const size = vector.length;
  const augmented = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (augmented[pivot][column] === 0) throw new Error('Singular BYM2 oracle system');
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    for (let row = column + 1; row < size; row++) {
      const multiplier = augmented[row][column] / augmented[column][column];
      for (let entry = column + 1; entry <= size; entry++) {
        augmented[row][entry] -= multiplier * augmented[column][entry];
      }
    }
  }
  const result = new Array<number>(size).fill(0);
  for (let row = size - 1; row >= 0; row--) {
    let value = augmented[row][size];
    for (let column = row + 1; column < size; column++) {
      value -= augmented[row][column] * result[column];
    }
    result[row] = value / augmented[row][row];
  }
  return result;
}

/**
 * Independent full-space constrained Newton solve. The graph scale uses the identity
 * Q^+ = (Q + 11'/n)^-1 - 11'/n; the spatial constraint is an explicit multiplier in the
 * Hessian system. Neither calculation uses the GPU's grounded parameterization.
 */
export function computeBYM2Binary64Oracle(input: BYM2OracleInput) {
  const {counts, expectedCounts, adjacency, mixing, precision} = input;
  const size = counts.length;
  const dimension = 2 * size;
  const laplacian = adjacency.map((row, rowIndex) =>
    row.map((weight, column) =>
      column === rowIndex ? row.reduce((sum, value) => sum + value, 0) : -weight
    )
  );
  const augmentedPrecision = laplacian.map(row => row.map(value => value + 1 / size));
  const logVariances = laplacian.map((_, row) => {
    const unit = Array.from({length: size}, (_, column) => Number(row === column));
    return Math.log(solveDenseSystem(augmentedPrecision, unit)[row] - 1 / size);
  });
  const scale = Math.exp(logVariances.reduce((sum, value) => sum + value, 0) / size);
  const spatialCoefficient = Math.sqrt(mixing / precision);
  const independentCoefficient = Math.sqrt((1 - mixing) / precision);
  const spatialPrecision = laplacian.map(row => row.map(value => value * scale));
  const predict = (coordinates: number[]) =>
    Array.from({length: size}, (_, row) => {
      const logRisk =
        spatialCoefficient * coordinates[row] + independentCoefficient * coordinates[size + row];
      return {logRisk, mean: expectedCounts[row] * Math.exp(logRisk)};
    });
  const objective = (coordinates: number[]) => {
    let value = 0;
    for (const [row, {logRisk}] of predict(coordinates).entries()) {
      const expected = expectedCounts[row];
      value +=
        expected * (Math.expm1(logRisk) - logRisk) +
        (expected - counts[row]) * logRisk +
        0.5 * coordinates[size + row] ** 2;
      for (let column = 0; column < size; column++) {
        value += 0.5 * spatialPrecision[row][column] * coordinates[row] * coordinates[column];
      }
    }
    return value;
  };

  let coordinates = new Array<number>(dimension).fill(0);
  for (let iteration = 0; iteration < 100; iteration++) {
    const gradient = new Array<number>(dimension).fill(0);
    const kkt = Array.from({length: dimension + 1}, () => new Array<number>(dimension + 1).fill(0));
    const prediction = predict(coordinates);
    for (const [row, {mean, logRisk}] of prediction.entries()) {
      const expected = expectedCounts[row];
      const residual = expected - counts[row] + expected * Math.expm1(logRisk);
      const independentIndex = size + row;
      gradient[row] = spatialCoefficient * residual;
      gradient[independentIndex] =
        independentCoefficient * residual + coordinates[independentIndex];
      for (let column = 0; column < size; column++) {
        kkt[row][column] = spatialPrecision[row][column];
        gradient[row] += spatialPrecision[row][column] * coordinates[column];
      }
      kkt[row][row] += mean * spatialCoefficient ** 2;
      kkt[independentIndex][independentIndex] = 1 + mean * independentCoefficient ** 2;
      kkt[row][independentIndex] = kkt[independentIndex][row] =
        mean * spatialCoefficient * independentCoefficient;
      kkt[row][dimension] = kkt[dimension][row] = 1;
    }
    const spatialGradientMean =
      gradient.slice(0, size).reduce((sum, value) => sum + value, 0) / size;
    const constraint = coordinates.slice(0, size).reduce((sum, value) => sum + value, 0);
    if (
      Math.abs(constraint) < 2e-11 &&
      gradient.every(
        (value, index) => Math.abs(value - (index < size ? spatialGradientMean : 0)) < 2e-11
      )
    ) {
      return {
        scale,
        structuredEffects: coordinates.slice(0, size).map(value => spatialCoefficient * value),
        unstructuredEffects: coordinates.slice(size).map(value => independentCoefficient * value),
        logRelativeRisks: prediction.map(value => value.logRisk),
        fittedCounts: prediction.map(value => value.mean)
      };
    }
    const direction = solveDenseSystem(kkt, [...gradient.map(value => -value), -constraint]);
    const currentObjective = objective(coordinates);
    let accepted = false;
    for (let step = 1; step >= 2 ** -32; step /= 2) {
      const candidate = coordinates.map((value, index) => value + step * direction[index]);
      if (
        objective(candidate) <=
        currentObjective + 16 * Number.EPSILON * Math.max(1, Math.abs(currentObjective))
      ) {
        coordinates = candidate;
        accepted = true;
        break;
      }
    }
    if (!accepted) throw new Error('BYM2 oracle line search did not descend');
  }
  throw new Error('BYM2 oracle did not converge');
}
