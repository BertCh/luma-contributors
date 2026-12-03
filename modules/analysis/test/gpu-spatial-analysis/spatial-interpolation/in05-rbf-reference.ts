// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ReferencePoint = readonly [number, number];
export type ReferenceKernel = 'gaussian' | 'inverse-multiquadric' | 'inverse-quadratic';

/** Squared distance rounds up, while the Euclidean distance rounds to 1. */
export const ROUNDED_DISTANCE_TIE_HEIGHT = 5 / 16384;

function radial(kernel: ReferenceKernel, separation: number): number {
  switch (kernel) {
    case 'gaussian':
      return Math.exp(-(separation ** 2));
    case 'inverse-multiquadric':
      return 1 / Math.sqrt(1 + separation ** 2);
    case 'inverse-quadratic':
      return 1 / (1 + separation ** 2);
  }
}

/** One nearest Gaussian basis. Rounds the float64 Euclidean distance for float32 row ordering. */
export function predictNearestRBF(
  positions: readonly ReferencePoint[],
  values: readonly number[],
  sampleSmoothing: readonly number[],
  query: ReferencePoint,
  searchRadius: number
): number {
  if (!Number.isFinite(query[0]) || !Number.isFinite(query[1])) return Number.NaN;
  const rows = positions.flatMap((point, row) => {
    if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) return [];
    const separation = Math.fround(Math.hypot(point[0] - query[0], point[1] - query[1]));
    return Number.isFinite(separation) &&
      separation <= searchRadius &&
      Number.isFinite(values[row]) &&
      Number.isFinite(sampleSmoothing[row]) &&
      sampleSmoothing[row] >= 0
      ? [{row, separation}]
      : [];
  });
  rows.sort((first, second) => first.separation - second.separation || first.row - second.row);
  const nearest = rows[0];
  return nearest
    ? (values[nearest.row] * radial('gaussian', nearest.separation)) /
        (1 + sampleSmoothing[nearest.row])
    : Number.NaN;
}

/** Two symmetric rows at x=0,2. Diagonalize in the constant and alternating eigenvectors. */
export function predictTwoSampleGlobalRBF(
  kernel: ReferenceKernel,
  query: number,
  epsilon: number,
  smoothing: number,
  oneIteration = false
): number {
  const diagonal = 1 + smoothing;
  const offDiagonal = radial(kernel, 2 * epsilon);
  const firstBasis = radial(kernel, Math.abs(query) * epsilon);
  const secondBasis = radial(kernel, Math.abs(query - 2) * epsilon);
  // The observations are [2,-1]. The first (diagonal-preconditioned) steepest descent step has
  // scalar (b^T b)/(b^T A b) along b; all diagonal preconditioner factors cancel.
  if (oneIteration) return (5 * (2 * firstBasis - secondBasis)) / (5 * diagonal - 4 * offDiagonal);
  const constantCoefficient = 0.5 / (diagonal + offDiagonal);
  const alternatingCoefficient = 1.5 / (diagonal - offDiagonal);
  return (
    (firstBasis + secondBasis) * constantCoefficient +
    (firstBasis - secondBasis) * alternatingCoefficient
  );
}

/** Ordinary kriging with unit covariance at zero and no covariance to any other point. */
export function predictIndependentOrdinaryKriging(values: readonly number[]) {
  // With cross-covariances zero, minimizing sum_i(w_i^2) subject to sum_i(w_i)=1 gives 1/N.
  const weight = 1 / values.length;
  return {
    prediction: values.reduce((sum, value) => sum + value, 0) * weight,
    variance: 1 + weight,
    weight
  };
}
