// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const GRADED_COUPLED_TENSOR = [2 ** 90, 1, 0, 0, 1, 0];
// Eliminating the large first coordinate perturbs the lower 2×2 block by O(2^-90).
// Its eigenpairs are (±1, (1, ±1) / sqrt(2)) to float32 and float64 precision.
export const GRADED_COUPLED_EIGENVALUES = [2 ** 90, 1, -1];
export const GRADED_COUPLED_SMALL_DIRECTIONS = [
  [0, Math.SQRT1_2, Math.SQRT1_2],
  [0, Math.SQRT1_2, -Math.SQRT1_2]
];

/** Float64 eigenvalues and corresponding eigenvector columns for one packed symmetric tensor. */
export function solveTensorOracle(triangle: ArrayLike<number>, dimension: 2 | 3) {
  const matrix = new Float64Array(dimension ** 2);
  let element = 0;
  for (let row = 0; row < dimension; row++) {
    for (let column = row; column < dimension; column++) {
      matrix[row * dimension + column] = triangle[element];
      matrix[column * dimension + row] = triangle[element++];
    }
  }
  const {values, vectors} = solveTensorInDoublePrecision(matrix, dimension);
  const order = [...values.keys()].sort((left, right) => values[right] - values[left]);
  const eigenvalues = order.map(column => values[column]);
  const eigenvectors = order.map(column =>
    Array.from({length: dimension}, (_, row) => vectors[row * dimension + column])
  );
  const axes = eigenvalues.map(value => Math.sqrt(Math.abs(value)));
  const mean = eigenvalues.reduce((sum, value) => sum + value, 0) / dimension;
  const norm = Math.hypot(...eigenvalues);
  const fractional =
    norm === 0
      ? 0
      : (Math.sqrt(dimension / (dimension - 1)) *
          Math.hypot(...eigenvalues.map(value => value - mean))) /
        norm;
  const [major, middle, minor = 0] = eigenvalues.map(Math.abs).sort((left, right) => right - left);
  const trace = major + middle + minor;
  const anisotropy =
    trace === 0
      ? [0, 0, 0, 0]
      : [fractional, (major - middle) / trace, (2 * (middle - minor)) / trace, (3 * minor) / trace];
  return {matrix, eigenvalues, eigenvectors, axes, anisotropy};
}

// Float64 needs no scaling for float32 inputs. Rotate any nonzero coupling, even when
// a global tolerance against the largest eigenvalue would hide an entire smaller eigenspace.
function solveTensorInDoublePrecision(input: Float64Array, dimension: 2 | 3) {
  const matrix = input.slice();
  const vectors = new Float64Array(matrix.length);
  for (let row = 0; row < dimension; row++) vectors[row * dimension + row] = 1;
  for (let iteration = 0; iteration < 32; iteration++) {
    let rotated = false;
    for (let first = 0; first < dimension - 1; first++) {
      for (let second = first + 1; second < dimension; second++) {
        const coupling = matrix[first * dimension + second];
        if (coupling === 0) continue;
        rotated = true;
        const firstDiagonal = first * dimension + first;
        const secondDiagonal = second * dimension + second;
        const gap = matrix[secondDiagonal] - matrix[firstDiagonal];
        const angle = Math.atan2(gap < 0 ? -2 * coupling : 2 * coupling, Math.abs(gap)) / 2;
        const cosine = Math.cos(angle);
        const sine = Math.sin(angle);
        const correction = Math.tan(angle) * coupling;
        matrix[firstDiagonal] -= correction;
        matrix[secondDiagonal] += correction;
        matrix[first * dimension + second] = 0;
        matrix[second * dimension + first] = 0;
        for (let row = 0; row < dimension; row++) {
          const firstIndex = row * dimension + first;
          const secondIndex = row * dimension + second;
          const firstVector = vectors[firstIndex];
          const secondVector = vectors[secondIndex];
          vectors[firstIndex] = cosine * firstVector - sine * secondVector;
          vectors[secondIndex] = sine * firstVector + cosine * secondVector;
          if (row === first || row === second) continue;
          const firstEntry = matrix[firstIndex];
          const secondEntry = matrix[secondIndex];
          matrix[first * dimension + row] = matrix[firstIndex] =
            cosine * firstEntry - sine * secondEntry;
          matrix[second * dimension + row] = matrix[secondIndex] =
            sine * firstEntry + cosine * secondEntry;
        }
      }
    }
    if (!rotated) break;
  }
  const values = Float64Array.from(
    {length: dimension},
    (_, axis) => matrix[axis * (dimension + 1)]
  );
  return {values, vectors};
}

/** Builds a packed tensor from a specified orthonormal frame and spectrum. */
export function packRotatedTensor(eigenvalues: readonly number[], frame: readonly number[][]) {
  const triangle: number[] = [];
  for (let row = 0; row < eigenvalues.length; row++) {
    for (let column = row; column < eigenvalues.length; column++) {
      triangle.push(
        eigenvalues.reduce(
          (sum, value, axis) => sum + value * frame[axis][row] * frame[axis][column],
          0
        )
      );
    }
  }
  return triangle;
}

export const THREE_DIMENSIONAL_FRAME = [
  [1 / 3, 2 / 3, 2 / 3],
  [2 / 3, 1 / 3, -2 / 3],
  [-2 / 3, 2 / 3, -1 / 3]
];

/** Independent float64 box average of valid gradient outer products. */
export function computeStructureTensorOracle(
  width: number,
  height: number,
  radius: number,
  column: readonly number[],
  row: readonly number[]
): Array<number[] | null> {
  return Array.from({length: width * height}, (_, index) => {
    if (!Number.isFinite(column[index]) || !Number.isFinite(row[index])) return null;
    const centerColumn = index % width;
    const centerRow = Math.floor(index / width);
    let columnSquare = 0;
    let cross = 0;
    let rowSquare = 0;
    let count = 0;
    // Scan the small test raster so this oracle exercises a different border calculation.
    for (let neighbor = 0; neighbor < width * height; neighbor++) {
      if (
        Math.abs((neighbor % width) - centerColumn) > radius ||
        Math.abs(Math.floor(neighbor / width) - centerRow) > radius ||
        !Number.isFinite(column[neighbor]) ||
        !Number.isFinite(row[neighbor])
      )
        continue;
      columnSquare += column[neighbor] ** 2;
      cross += column[neighbor] * row[neighbor];
      rowSquare += row[neighbor] ** 2;
      count++;
    }
    return [columnSquare / count, cross / count, rowSquare / count];
  });
}
