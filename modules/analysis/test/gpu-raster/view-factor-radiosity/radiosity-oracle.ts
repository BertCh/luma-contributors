// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {coaxialDiscFactor} from './view-factor-oracle';

/** Dense float64 Jacobi reference. Its residual is evaluated at the reported iterate. */
export function solveRadiosityOracle(
  factors: readonly (readonly number[])[],
  emission: readonly number[],
  reflectance: readonly number[],
  maximumIterations: number,
  tolerance: number,
  roundEstimate = (value: number) => value
) {
  let estimate = emission.map(() => 0);
  for (let iterationCount = 0; iterationCount <= maximumIterations; iterationCount++) {
    const reflected = factors.map(
      (row, index) =>
        reflectance[index] * row.reduce((sum, weight, column) => sum + weight * estimate[column], 0)
    );
    const candidate = reflected.map((value, index) => emission[index] + value);
    const residual = Math.max(
      ...reflected.map((value, index) => {
        const source = emission[index];
        const current = estimate[index];
        const difference = source - current;
        // Compensate the subtraction in float64 before cancellation with the reflected term.
        const error =
          Math.abs(source) >= Math.abs(current)
            ? source - difference - current
            : -current - difference + source;
        return Math.abs(difference + value + error);
      })
    );
    if (residual <= tolerance || iterationCount === maximumIterations) {
      return {
        radiosity: estimate,
        iterationCount,
        residual,
        converged: Number(residual <= tolerance),
        iterationLimitReached: Number(residual > tolerance)
      };
    }
    estimate = candidate.map(roundEstimate);
  }
  throw new Error('Oracle requires a nonnegative iteration budget');
}

/** The corresponding exact float64 equation retains the term lost at float32 storage. */
export function createRoundedStall() {
  return {
    factors: [
      [0, 1],
      [1, 0]
    ],
    emission: [2 ** 24, 1],
    reflectance: [0.5, 0],
    maximumIterations: 2
  };
}

/** Identical rows make this row multiplier the nonzero eigenvalue. */
export function createNoncontractingRows() {
  const row = [1, 2 ** -25, 2 ** -25, 2 ** -25, 2 ** -25];
  const reflectance = 1 - 2 ** -24;
  const eigenvalue = reflectance * row.reduce((sum, weight) => sum + weight, 0);
  return {
    factors: Array.from({length: 5}, () => row),
    emission: [1, 2, 3, 4, 5],
    reflectance: Array<number>(5).fill(reflectance),
    eigenvalue
  };
}

/** Inner sphere sees the enclosing sphere entirely; the enclosing sphere sees itself as well. */
export function createConcentricSpheres() {
  const emission = [4, 1];
  const reflectance = [0.25, 0.5];
  const innerToOuter = 1;
  const outerToInner = 1 / 4;
  const outerToOuter = 1 - outerToInner;
  const outer =
    (emission[1] + reflectance[1] * outerToInner * emission[0]) /
    (1 - reflectance[1] * (outerToOuter + outerToInner * reflectance[0] * innerToOuter));
  return {
    factors: [
      [0, innerToOuter],
      [outerToInner, outerToOuter]
    ],
    emission,
    reflectance,
    exact: [emission[0] + reflectance[0] * innerToOuter * outer, outer]
  };
}

/** Equal-area enclosure with full angular coverage and a reciprocal opposing/adjacent split. */
export function createClosedBox() {
  const factors = Array.from({length: 6}, (_, source) =>
    Array.from({length: 6}, (_, destination): number =>
      source === destination ? 0 : (source ^ 1) === destination ? 0.25 : 0.1875
    )
  );
  return {factors, emission: [9, 0, 3, 1, 7, 2], reflectance: [0.2, 0.7, 0.5, 0.3, 0.6, 0.25]};
}

export function createCoaxialDiscs() {
  const firstRadius = 1;
  const secondRadius = 2;
  const gap = 1.5;
  const forward = coaxialDiscFactor(firstRadius, secondRadius, gap);
  const reverse = coaxialDiscFactor(secondRadius, firstRadius, gap);
  const emission = [10, 2];
  const reflectance = [0.5, 0.75];
  const forwardCoupling = reflectance[0] * forward;
  const reverseCoupling = reflectance[1] * reverse;
  const first =
    (emission[0] + forwardCoupling * emission[1]) / (1 - forwardCoupling * reverseCoupling);
  return {
    factors: [
      [0, forward],
      [reverse, 0]
    ],
    emission,
    reflectance,
    exact: [first, emission[1] + reverseCoupling * first]
  };
}
