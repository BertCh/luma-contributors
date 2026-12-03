// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** [sweep budget, zero-based spherical slot]. */
export const EXTENDED_SWEEP_CASES = [
  [1, 1],
  [1, 2],
  [1, 3],
  [1, 4],
  [1, 5],
  [1, 6],
  [1, 7],
  [4, 7]
] as const;

/** Assemble bin-major upper triangles from full row-major matrices. */
function packUpperTriangles(variableCount: number, matrices: readonly number[][]): Float32Array {
  const entries: number[] = [];
  for (const matrix of matrices) {
    for (let row = 0; row < variableCount; row++) {
      for (let column = row; column < variableCount; column++) {
        entries.push(matrix[row * variableCount + column]);
      }
    }
  }
  return Float32Array.from(entries);
}

/** A signed, dense input with eigenvalues 3 (seven times) and -1. */
export function getExtendedProjectionCase(maximumIterations: number) {
  const variableCount = 8;
  const signs = [1, -1, 1, 1, -1, 1, -1, -1];
  const diagonal = (index: number) => (index % 9 === 0 ? 1 : 0);
  const outerProduct = Array.from(
    {length: 64},
    (_, index) => signs[Math.floor(index / 8)] * signs[index % 8]
  );
  const mean = outerProduct.map((value, index) => 3 * diagonal(index) - value / 2);
  const missing = mean.slice();
  missing[63] = Number.NaN;
  const zeroBudget = maximumIterations === 0;
  return {
    options: {layout: 'extended' as const, variableCount, structureCount: 1, maximumIterations},
    input: {
      distances: Float32Array.of(1, 2, 3),
      pairCounts: Uint32Array.of(1, 3, 9),
      semivariances: packUpperTriangles(variableCount, [
        mean.map((value, index) => value + 0.75 * diagonal(index)),
        mean.map((value, index) => value - 0.25 * diagonal(index)),
        missing
      ]),
      // Unit spherical with range one, so the shape equals one at every supplied lag.
      parameters: Float32Array.of(1e-5, 0, 0, 1, 1)
    },
    matrices: outerProduct.map((value, index) =>
      zeroBudget ? 0 : 3 * diagonal(index) - (3 / 8) * value
    ),
    // The weighted within-bin variance is 8*(.75²/4 + 3*.25²/4) = 1.5. Add either the
    // mean's squared norm (7*3² + (-1)²) or the squared norm of its negative eigenspace (1).
    residual: zeroBudget ? 65.5 : 2.5,
    relativeChange: maximumIterations === 1 ? 1 : 0,
    iterationCount: Math.min(maximumIterations, 2),
    converged: Number(maximumIterations >= 2),
    iterationLimitReached: Number(maximumIterations < 2)
  };
}

/** Six variables and eight structures. The nonzero spherical block can occupy any later slot. */
export function getExtendedSweepCase(maximumIterations: number, sphericalSlot = 7) {
  const variableCount = 6;
  const structureCount = 8;
  const components = [1, -1, 0, 0, 1, -1];
  const outerProduct = Array.from(
    {length: variableCount ** 2},
    (_, index) => components[Math.floor(index / variableCount)] * components[index % variableCount]
  );
  // Seven unit nuggets have distinct range words but the same constant shape. The spherical
  // structure has range two and shape g = (11/16, 1). The empirical matrices are g times vv^T.
  const parameters = new Float32Array(1 + 4 * structureCount);
  parameters[0] = 1e-5;
  for (let structure = 0; structure < structureCount; structure++) {
    parameters.set(
      structure === sphericalSlot ? [0, 0, 1, 2] : [0, 1, 0, structure + 1],
      1 + 4 * structure
    );
  }
  // m = E[g] = 59/64, E[g²] = 889/1024. The first update absorbs the mean remaining after
  // the previous sweep. Other nuggets before the spherical block see zero mean. Regressing
  // the residual on g leaves a fraction r = m²/E[g²] of the previous gap to one. Nuggets after
  // that spherical update see a negative multiple of vv^T and project it to zero.
  const retainedFraction = 3481 / 3556;
  const firstCoefficient = (59 / 64) * retainedFraction ** (maximumIterations - 1);
  const lastCoefficient = 1 - retainedFraction ** maximumIterations;
  const previousFirst = maximumIterations === 1 ? 0 : firstCoefficient / retainedFraction;
  const previousLast = 1 - retainedFraction ** (maximumIterations - 1);
  return {
    options: {layout: 'extended' as const, variableCount, structureCount, maximumIterations},
    input: {
      distances: Float32Array.of(1, 2),
      pairCounts: Uint32Array.of(1, 3),
      semivariances: packUpperTriangles(variableCount, [
        outerProduct.map(value => (11 / 16) * value),
        outerProduct
      ]),
      parameters
    },
    matrices: Array.from({length: structureCount}, (_, structure) => {
      const coefficient =
        structure === 0 ? firstCoefficient : structure === sphericalSlot ? lastCoefficient : 0;
      return outerProduct.map(value => coefficient * value);
    }).flat(),
    // The first-sweep scatter is Var(g)*r. Each later sweep scales the residual by r.
    // The squared Frobenius norm of vv^T is (v^T v)^2 = 16.
    residual: 16 * (75 / 4096) * retainedFraction ** (2 * maximumIterations - 1),
    relativeChange:
      Math.max(Math.abs(firstCoefficient - previousFirst), lastCoefficient - previousLast) /
      Math.max(firstCoefficient, previousFirst, lastCoefficient)
  };
}

/** An unrepresentable total sill in the eighth structure, with usable zero observations. */
export function getExtendedOverflowCase() {
  const fixture = getExtendedSweepCase(1);
  const {parameters} = fixture.input;
  parameters.set([2 ** 127, 2 ** 127, 1], 30);
  return {
    options: {...fixture.options, maximumIterations: 0},
    input: {
      distances: Float32Array.of(1),
      pairCounts: Uint32Array.of(1),
      semivariances: new Float32Array(21),
      parameters
    }
  };
}

/** An exact PSD fit with one high-variance variable and a small coupled rank-one block. */
export function getExtendedMixedScaleCase() {
  const variableCount = 8;
  const matrices = Array<number>(64).fill(0);
  matrices[0] = 2 ** 24;
  matrices[54] = matrices[55] = matrices[62] = matrices[63] = 1;
  return {
    input: {
      distances: Float32Array.of(1),
      pairCounts: Uint32Array.of(1),
      semivariances: packUpperTriangles(variableCount, [matrices]),
      parameters: Float32Array.of(1e-5, 0, 1, 0, 1)
    },
    options: {
      layout: 'extended' as const,
      variableCount,
      structureCount: 1,
      maximumIterations: 2
    },
    matrices
  };
}

/** Largest absolute error over every entry of every structure. NaN propagates. */
export function getExtendedFitMaximumError(
  actual: ArrayLike<number>,
  expected: readonly number[]
): number {
  if (actual.length !== expected.length) return Infinity;
  return expected.reduce(
    (error, value, index) => Math.max(error, Math.abs(actual[index] - value)),
    0
  );
}

/** A Gram reconstruction from reported loading rows, independent of their eigenvector basis. */
export function reconstructExtendedFitMatrices(
  loadings: ArrayLike<number>,
  variableCount: number
): number[] {
  const squareLength = variableCount ** 2;
  return Array.from({length: loadings.length}, (_, index) => {
    const structureStart = index - (index % squareLength);
    const rowStart =
      structureStart + Math.floor((index % squareLength) / variableCount) * variableCount;
    const columnStart = structureStart + (index % variableCount) * variableCount;
    let value = 0;
    for (let component = 0; component < variableCount; component++) {
      value += loadings[rowStart + component] * loadings[columnStart + component];
    }
    return value;
  });
}
