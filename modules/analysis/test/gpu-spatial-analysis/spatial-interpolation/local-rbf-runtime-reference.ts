// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LOCAL_RBF_TEST_POSITIONS = [
  [0, 0],
  [2, 0],
  [-2, 0],
  [8, 3]
];
export const LOCAL_RBF_TEST_VALUES = [2, 8, 100, 900];
export const LOCAL_RBF_TEST_QUERIES = [
  [0, 0],
  [0, 1],
  [1, 0],
  [0, 4]
];
export const LOCAL_RBF_TEST_CSR_ROWS = [
  [3, 2, 1, 0],
  [2, 1, 3],
  [3, 2, 1, 0],
  [3, 2, 1, 0]
];

export const THIN_PLATE_TEST_POSITIONS = [
  [-1, -1],
  [1, -1],
  [-1, 1],
  [1, 1]
];
export const THIN_PLATE_TEST_VALUES = [0, 0, 2, 6];
export const THIN_PLATE_TEST_QUERIES = [
  [1, 1],
  [1, -1],
  [0, 0]
];

/** Float64 closed-form inverse-quadratic fit for this fixture with at most two neighbors. */
export function predictLocalRBFReference(
  query: readonly number[],
  epsilon = 1,
  smoothing = 0,
  searchRadius = Infinity,
  sampleSmoothing?: readonly number[],
  allowedRows?: readonly number[]
): {prediction: number; neighborCount: number} {
  const neighbors = LOCAL_RBF_TEST_POSITIONS.map(([positionX, positionY], row) => ({
    row,
    distance: Math.hypot(positionX - query[0], positionY - query[1])
  }))
    .filter(
      neighbor => (allowedRows?.includes(neighbor.row) ?? true) && neighbor.distance <= searchRadius
    )
    .sort((first, second) => first.distance - second.distance || first.row - second.row)
    .slice(0, 2);
  const [first, second] = neighbors;
  const basis = (distance: number) => 1 / (1 + (epsilon * distance) ** 2);
  if (!first) return {prediction: NaN, neighborCount: 0};
  const firstDiagonal = 1 + (sampleSmoothing?.[first.row] ?? smoothing);
  const firstValue = LOCAL_RBF_TEST_VALUES[first.row];
  if (!second) {
    return {prediction: (firstValue / firstDiagonal) * basis(first.distance), neighborCount: 1};
  }
  const secondDiagonal = 1 + (sampleSmoothing?.[second.row] ?? smoothing);
  const secondValue = LOCAL_RBF_TEST_VALUES[second.row];
  const firstPosition = LOCAL_RBF_TEST_POSITIONS[first.row];
  const secondPosition = LOCAL_RBF_TEST_POSITIONS[second.row];
  const cross = basis(
    Math.hypot(firstPosition[0] - secondPosition[0], firstPosition[1] - secondPosition[1])
  );
  // Inverse of [firstDiagonal, cross; cross, secondDiagonal]. No equilibration or pivoting.
  const determinant = firstDiagonal * secondDiagonal - cross * cross;
  const firstCoefficient = (secondDiagonal * firstValue - cross * secondValue) / determinant;
  const secondCoefficient = (firstDiagonal * secondValue - cross * firstValue) / determinant;
  return {
    prediction:
      firstCoefficient * basis(first.distance) + secondCoefficient * basis(second.distance),
    neighborCount: 2
  };
}

/** Prediction for the square's affine trend plus a checkerboard residual. */
export function predictThinPlateSquareReference(epsilon = 1, smoothing = 0): number[] {
  // The residual [1, -1, -1, 1] is orthogonal to [1, x, y]. Its eigenvalue is the
  // radial value at the opposite corner minus twice the radial value at an adjacent corner.
  // With phi(r) = r² log(r), this difference is 4 * epsilon² * log(2).
  const residualEigenvalue = 4 * epsilon ** 2 * Math.LN2;
  const remainingResidual = residualEigenvalue / (residualEigenvalue + smoothing);
  // The trend is 2 + x + 2y. The checkerboard terms cancel at the center.
  return [5 + remainingResidual, 1 - remainingResidual, 2];
}
