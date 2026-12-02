// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterSpectralPoissonBoundary} from '../../../src/raster-analysis/spectral-poisson';

export type SpectralPoissonOracleGrid = {
  width: number;
  height: number;
  columnSpacing: number;
  rowSpacing: number;
  boundary: GPURasterSpectralPoissonBoundary;
  alpha: number;
};

/** Independent cell stencil, with local ghost cells instead of an extended transform grid. */
export function applyPoissonStencil(
  values: ArrayLike<number>,
  grid: SpectralPoissonOracleGrid
): Float64Array {
  const {width, height, columnSpacing, rowSpacing, boundary, alpha} = grid;
  return Float64Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    const center = values[index];
    const neighbor = (otherColumn: number, otherRow: number): number => {
      if (otherColumn >= 0 && otherColumn < width && otherRow >= 0 && otherRow < height) {
        return values[otherRow * width + otherColumn];
      }
      if (boundary === 'periodic') {
        return values[((otherRow + height) % height) * width + ((otherColumn + width) % width)];
      }
      return boundary === 'neumann' ? center : -center;
    };
    return (
      (2 * center - neighbor(column - 1, row) - neighbor(column + 1, row)) / columnSpacing ** 2 +
      (2 * center - neighbor(column, row - 1) - neighbor(column, row + 1)) / rowSpacing ** 2 +
      alpha * center
    );
  });
}

/** Unweighted forcing projection for the singular boundary/alpha combinations. */
export function getRemovedForcingMean(
  forcing: ArrayLike<number>,
  grid: SpectralPoissonOracleGrid
): number {
  if (grid.alpha !== 0 || grid.boundary === 'dirichlet') return 0;
  return getForcingMean(forcing);
}

/** Float64 Neumaier sum for the small host oracle and its float32 inputs. */
export function getForcingMean(forcing: ArrayLike<number>): number {
  let sum = 0;
  let correction = 0;
  for (const value of Array.from(forcing)) {
    const total = sum + value;
    correction += Math.abs(sum) >= Math.abs(value) ? sum - total + value : value - total + sum;
    sum = total;
  }
  return (sum + correction) / forcing.length;
}

/** Small test grids only. Build the stencil matrix and solve it directly in float64. */
export function solvePoissonOnCPU(
  forcing: ArrayLike<number>,
  grid: SpectralPoissonOracleGrid
): Float64Array {
  const count = grid.width * grid.height;
  const hasConstantMode = grid.boundary !== 'dirichlet';
  const forcingMean = hasConstantMode ? getForcingMean(forcing) : 0;
  const constant = hasConstantMode && grid.alpha !== 0 ? forcingMean / grid.alpha : 0;
  const meanGauge = hasConstantMode
    ? Math.max(1 / grid.columnSpacing ** 2, 1 / grid.rowSpacing ** 2, grid.alpha) / count
    : 0;
  const matrix = Array.from({length: count}, () => new Float64Array(count));
  const basis = new Float64Array(count);
  for (let column = 0; column < count; column++) {
    basis[column] = 1;
    const stencilColumn = applyPoissonStencil(basis, grid);
    basis[column] = 0;
    // Pin the mean-zero solve even when alpha rounds out of the stencil diagonal.
    for (let row = 0; row < count; row++) matrix[row][column] = stencilColumn[row] + meanGauge;
  }
  const solution = Float64Array.from(forcing, value => value - forcingMean);
  // The gauged or screened stencil matrix is symmetric positive definite.
  for (let pivot = 0; pivot < count; pivot++) {
    for (let row = pivot + 1; row < count; row++) {
      const multiplier = matrix[row][pivot] / matrix[pivot][pivot];
      for (let column = pivot + 1; column < count; column++) {
        matrix[row][column] -= multiplier * matrix[pivot][column];
      }
      solution[row] -= multiplier * solution[pivot];
    }
  }
  for (let row = count - 1; row >= 0; row--) {
    for (let column = row + 1; column < count; column++) {
      solution[row] -= matrix[row][column] * solution[column];
    }
    solution[row] /= matrix[row][row];
  }
  return solution.map(value => value + constant);
}

/** Mixed analytic modes with both axes, including the highest Dirichlet column mode. */
export function makePoissonMode(grid: SpectralPoissonOracleGrid): Float64Array {
  const {width, height, boundary, alpha} = grid;
  return Float64Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    if (boundary === 'periodic') {
      const columnMode = Math.cos((2 * Math.PI * column) / width);
      const rowMode = Math.sin((2 * Math.PI * row) / height);
      return columnMode - 0.5 * rowMode + 0.25 * columnMode * rowMode + (alpha > 0 ? 2 : 0);
    }
    if (boundary === 'neumann') {
      const columnMode = Math.cos((Math.PI * (column + 0.5)) / width);
      const rowMode = Math.cos((Math.PI * (row + 0.5)) / height);
      return columnMode - 0.5 * rowMode + 0.25 * columnMode * rowMode + (alpha > 0 ? 2 : 0);
    }
    const columnMode = Math.sin((Math.PI * (column + 0.5)) / width);
    const rowMode = Math.sin((Math.PI * (row + 0.5)) / height);
    return columnMode * rowMode + 0.5 * (-1) ** column * rowMode;
  });
}
