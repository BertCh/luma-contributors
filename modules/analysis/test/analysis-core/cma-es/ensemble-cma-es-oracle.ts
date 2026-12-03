// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const SPHERE_MINIMUM = [2, -1, 0.5] as const;

export function getSphereLoss(parameters: ArrayLike<number>): number {
  let sum = 0;
  for (let coordinate = 0; coordinate < SPHERE_MINIMUM.length; coordinate++) {
    sum += (parameters[coordinate] - SPHERE_MINIMUM[coordinate]) ** 2;
  }
  return sum;
}

export function getRosenbrockLoss(parameters: ArrayLike<number>): number {
  const [horizontal, vertical] = [parameters[0], parameters[1]];
  return (1 - horizontal) ** 2 + 100 * (vertical - horizontal ** 2) ** 2;
}

/** Closed-form distribution after one 2D update with lambda=4, m=0, sigma=1 and C=I. */
export function getFirstCMAESDistribution(first: readonly number[], second: readonly number[]) {
  const firstWeight = Math.log(2.5) / Math.log(3.125);
  const secondWeight = 1 - firstWeight;
  const effectiveMass = 1 / (firstWeight ** 2 + secondWeight ** 2);
  const mean = first.map((value, row) => firstWeight * value + secondWeight * second[row]);
  const length = Math.hypot(...mean);

  // With identity covariance and zero old paths, both new paths are scalar multiples of mean.
  const covarianceDecay = (4 + effectiveMass / 2) / (6 + effectiveMass);
  const covariancePathVariance = 1 - (1 - covarianceDecay) ** 2;
  const stepDecay = (effectiveMass + 2) / (7 + effectiveMass);
  const expectedLength = Math.SQRT2 * (1 - 1 / 8 + 1 / 84);
  const stepPathRatio =
    (length * Math.sqrt(effectiveMass * (1 - (1 - stepDecay) ** 2))) / expectedLength;
  const stepSize = Math.exp(((stepPathRatio - 1) * stepDecay) / (1 + stepDecay));
  const pathEnabled = length * Math.sqrt(effectiveMass) < (1.4 + 2 / 3) * expectedLength;

  const rankOneRate = 2 / (3.3 ** 2 + effectiveMass);
  const rankMuRate = (2 * (0.25 + (effectiveMass - 1) ** 2 / effectiveMass)) / (16 + effectiveMass);
  const identityWeight =
    1 - rankOneRate - rankMuRate + (pathEnabled ? 0 : rankOneRate * covariancePathVariance);
  const meanWeight = pathEnabled ? rankOneRate * covariancePathVariance * effectiveMass : 0;
  const variance = (row: number, column: number) =>
    stepSize ** 2 *
    ((row === column ? identityWeight : 0) +
      meanWeight * mean[row] * mean[column] +
      rankMuRate *
        (firstWeight * first[row] * first[column] + secondWeight * second[row] * second[column]));
  return {mean, covariance: [variance(0, 0), variance(0, 1), variance(1, 1)]};
}

/** Recover covariance of x = mean + transform * z from two independent normal vectors. */
export function getAffineCovariance(
  normal: readonly number[],
  mapped: readonly number[],
  mean: readonly number[]
): number[] {
  let first = 0;
  let second = 2;
  let determinant = 0;
  for (let left = 0; left < normal.length; left += 2) {
    for (let right = left + 2; right < normal.length; right += 2) {
      const cross = normal[left] * normal[right + 1] - normal[left + 1] * normal[right];
      if (Math.abs(cross) > Math.abs(determinant)) {
        first = left;
        second = right;
        determinant = cross;
      }
    }
  }
  const basis = mean.map((value, row) => {
    const firstStep = mapped[first + row] - value;
    const secondStep = mapped[second + row] - value;
    return [
      (firstStep * normal[second + 1] - secondStep * normal[first + 1]) / determinant,
      (normal[first] * secondStep - normal[second] * firstStep) / determinant
    ];
  });
  const inner = (row: number, column: number) =>
    basis[row][0] * basis[column][0] + basis[row][1] * basis[column][1];
  return [inner(0, 0), inner(0, 1), inner(1, 1)];
}
