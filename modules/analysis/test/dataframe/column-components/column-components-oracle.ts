// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ColumnScene = {
  values: Float32Array;
  columnCount: number;
  mask?: Uint32Array;
};

function cellIsValid({values, mask}: ColumnScene, index: number): boolean {
  return Number.isFinite(values[index]) && (mask === undefined || mask[index] !== 0);
}

/**
 * Binary64 two-pass reference. It first gathers the intersection explicitly, then centers
 * each sample at the arithmetic mean of that intersection. No GPU tiling or moment merge.
 */
export function computePairwiseCorrelation(scene: ColumnScene) {
  const {values, columnCount} = scene;
  const correlation: number[] = [];
  const pairCounts: number[] = [];
  const validity: number[] = [];
  for (let first = 0; first < columnCount; first++) {
    for (let second = 0; second < columnCount; second++) {
      const pairs: [number, number][] = [];
      for (let start = 0; start < values.length; start += columnCount) {
        if (cellIsValid(scene, start + first) && cellIsValid(scene, start + second)) {
          pairs.push([values[start + first], values[start + second]]);
        }
      }
      pairCounts.push(pairs.length);
      const firstMean = pairs.reduce((total, pair) => total + pair[0], 0) / pairs.length;
      const secondMean = pairs.reduce((total, pair) => total + pair[1], 0) / pairs.length;
      let firstScatter = 0;
      let secondScatter = 0;
      let crossScatter = 0;
      for (const [firstValue, secondValue] of pairs) {
        const firstResidual = firstValue - firstMean;
        const secondResidual = secondValue - secondMean;
        firstScatter += firstResidual ** 2;
        secondScatter += secondResidual ** 2;
        crossScatter += firstResidual * secondResidual;
      }
      const valid = pairs.length >= 2 && firstScatter > 0 && secondScatter > 0;
      correlation.push(valid ? crossScatter / Math.sqrt(firstScatter * secondScatter) : NaN);
      validity.push(Number(valid));
    }
  }
  return {correlation, pairCounts, validity};
}

/** Select complete rows once and form the sample covariance as a centered Gram matrix. */
export function computeCompleteCaseCovariance(scene: ColumnScene) {
  const {values, columnCount} = scene;
  const sourceRows = Array.from({length: values.length / columnCount}, (_, row) => row);
  const completeRows = sourceRows.filter(row => {
    for (let column = 0; column < columnCount; column++) {
      if (!cellIsValid(scene, row * columnCount + column)) return false;
    }
    return true;
  });
  const completeSet = new Set(completeRows);
  const mean = Array.from(
    {length: columnCount},
    (_, column) =>
      completeRows.reduce((sum, row) => sum + values[row * columnCount + column], 0) /
      completeRows.length
  );
  const covariance = Array.from({length: columnCount ** 2}, (_, index) => {
    if (completeRows.length < 2) return NaN;
    const first = Math.floor(index / columnCount);
    const second = index % columnCount;
    return (
      completeRows.reduce((sum, row) => {
        const start = row * columnCount;
        return (
          sum + (values[start + first] - mean[first]) * (values[start + second] - mean[second])
        );
      }, 0) /
      (completeRows.length - 1)
    );
  });
  return {
    mean,
    covariance,
    sourceRows,
    completeRows,
    validity: sourceRows.map(row => Number(completeRows.length >= 2 && completeSet.has(row)))
  };
}

/** Can reconstruct a covariance or an eigenspace projector by changing the component weights. */
export function sumLoadingOuterProducts(
  loadings: readonly number[],
  weights: readonly number[],
  columnCount: number
): number[] {
  return Array.from({length: columnCount ** 2}, (_, index) => {
    const row = Math.floor(index / columnCount);
    const column = index % columnCount;
    return weights.reduce((entry, weight, component) => {
      const start = component * columnCount;
      return entry + weight * loadings[start + row] * loadings[start + column];
    }, 0);
  });
}

/** Projection of original rows on the supplied basis, in binary64. */
export function projectColumnScores(
  scene: ColumnScene,
  mean: readonly number[],
  loadings: readonly number[],
  validity: readonly number[]
): number[] {
  const {columnCount, values} = scene;
  const componentCount = loadings.length / columnCount;
  return validity.flatMap((valid, row) =>
    Array.from({length: componentCount}, (_, component) => {
      if (!valid) return NaN;
      let score = 0;
      for (let column = 0; column < columnCount; column++) {
        score +=
          (values[row * columnCount + column] - mean[column]) *
          loadings[component * columnCount + column];
      }
      return score;
    })
  );
}

export const PAIRWISE_SCENE: ColumnScene = {
  columnCount: 4,
  values: Float32Array.of(
    0,
    0,
    NaN,
    7,
    1,
    1,
    200,
    7,
    0,
    200,
    0,
    7,
    1,
    -Infinity,
    1,
    7,
    Infinity,
    0,
    1,
    7,
    200,
    1,
    0,
    7
  ),
  mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 0, 1, 1, 1)
};

export const NUMPY_SCENE: ColumnScene = {
  columnCount: 4,
  values: Float32Array.of(
    1,
    5,
    2,
    7,
    200,
    100,
    2,
    7,
    3,
    0,
    1,
    7,
    4,
    1,
    5,
    7,
    -2,
    2,
    1,
    7,
    1,
    Infinity,
    3,
    7,
    1,
    1,
    -2,
    7
  ),
  mask: Uint32Array.of(
    1,
    1,
    1,
    1,
    1,
    1,
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1
  )
};

// Original complete rows [0, 2, 3, 4, 6], using NumPy 2.0.2. Generate with
// numpy.cov(rows, rowvar=False, ddof=1), then numpy.linalg.eigh(covariance).
// Reverse eigenpair order and give each vector a positive largest-magnitude loading.
export const NUMPY_REFERENCE = {
  mean: [1.4, 1.8, 1.4, 7],
  covariance: [5.3, -1.65, 2.8, 0, -1.65, 3.7, 0.6, 0, 2.8, 0.6, 6.3, 0, 0, 0, 0, 0],
  eigenvalues: [8.723179974613817, 4.9608110273029435, 1.6160089980832386, 0],
  loadings: [
    0.6646360863411621, -0.1304420562833121, 0.7356926958218933, 0, -0.40345796358004954,
    0.7660934529063713, 0.5003223891030988, 0, 0.6288724388593787, 0.6293533914793616,
    -0.45654546791801864, 0, 0, 0, 0, 1
  ]
};

/** A repeated leading eigenvalue in the non-axis-aligned plane x + y + z = 0. */
export const REPEATED_SCENE: ColumnScene = {
  columnCount: 3,
  values: Float32Array.of(1, -1, 0, 0, 1, -1, -1, 0, 1)
};
