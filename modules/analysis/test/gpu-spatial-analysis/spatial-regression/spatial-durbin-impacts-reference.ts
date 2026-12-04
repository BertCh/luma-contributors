// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Two directed edges form a return path, one exits to an island, and row sums differ.
export const DURBIN_IMPACT_WEIGHTS = [
  [0, 2, 0],
  [0.5, 0, 0.5],
  [0, 0, 0]
] as const;

function multiplyMatrices(
  left: readonly (readonly number[])[],
  right: readonly (readonly number[])[]
) {
  return left.map(row =>
    right[0].map((_, column) =>
      row.reduce((sum, value, inner) => sum + value * right[inner][column], 0)
    )
  );
}

/** Independent float64 oracle: solve `(I - rho W) D = beta I + theta W` by partial pivoting. */
export function getDenseDurbinImpacts(
  weights: readonly (readonly number[])[],
  rho: number,
  beta: number,
  theta: number,
  maximumPower?: number
): number[] {
  const rowCount = weights.length;
  const augmented = weights.map((row, rowIndex) => [
    ...row.map((value, column) => Number(rowIndex === column) - rho * value),
    ...row.map((value, column) => beta * Number(rowIndex === column) + theta * value)
  ]);
  for (let column = 0; column < rowCount; column++) {
    let pivot = column;
    for (let row = column + 1; row < rowCount; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const leading = augmented[column][column];
    if (leading === 0) throw new Error('Singular dense Durbin oracle');
    augmented[column] = augmented[column].map(value => value / leading);
    for (let row = 0; row < rowCount; row++) {
      if (row === column) continue;
      const multiple = augmented[row][column];
      augmented[row] = augmented[row].map(
        (value, index) => value - multiple * augmented[column][index]
      );
    }
  }
  const exact = augmented.map(row => row.slice(rowCount));
  let effects = exact;
  if (maximumPower !== undefined) {
    // The tail after retaining degree Q is (rho W)^Q * (D - beta I).
    const scaledWeights = weights.map(row => row.map(value => value * rho));
    let tail = exact.map((row, rowIndex) =>
      row.map((value, column) => value - beta * Number(rowIndex === column))
    );
    for (let power = 0; power < maximumPower; power++) {
      tail = multiplyMatrices(scaledWeights, tail);
    }
    effects = exact.map((row, rowIndex) =>
      row.map((value, column) => value - tail[rowIndex][column])
    );
  }
  let diagonal = 0;
  let offDiagonal = 0;
  for (const [rowIndex, row] of effects.entries()) {
    for (const [column, value] of row.entries()) {
      if (rowIndex === column) diagonal += value;
      else offDiagonal += value;
    }
  }
  return [diagonal, offDiagonal, diagonal + offDiagonal].map(value => value / rowCount);
}

/** Fixture power rows via explicit dense multiplication of W / ||W||_inf. */
export function getDenseDurbinMoments(
  weights: readonly (readonly number[])[],
  maximumPower: number
) {
  const largestRow = Math.max(
    ...weights.map(row => row.reduce((sum, value) => sum + Math.abs(value), 0))
  );
  // The GPU traces producer publishes scale one for an empty weight matrix.
  const infinityNorm = largestRow === 0 ? 1 : largestRow;
  const scaled = weights.map(row => row.map(value => value / infinityNorm));
  const powerTraces = new Float32Array(maximumPower);
  const powerSums = new Float32Array(maximumPower);
  let matrix = scaled;
  for (let power = 0; power < maximumPower; power++) {
    powerTraces[power] = matrix.reduce((sum, row, rowIndex) => sum + row[rowIndex], 0);
    powerSums[power] = matrix.reduce(
      (sum, row) => sum + row.reduce((rowSum, value) => rowSum + value, 0),
      0
    );
    matrix = multiplyMatrices(matrix, scaled);
  }
  return {powerTraces, powerSums, infinityNorm: Float32Array.of(infinityNorm)};
}

/** Pack ML estimate rows and fill the three unused inference columns with NaN. */
export function packDurbinFitTable(
  beta: readonly number[],
  thetaInFitOrder: readonly number[],
  rho: number
) {
  return Float32Array.from(
    [99, ...beta, ...thetaInFitOrder, rho].flatMap(estimate => [estimate, NaN, NaN, NaN])
  );
}
