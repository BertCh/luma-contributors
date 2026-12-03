// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Signed 3-by-2 design, chosen so applying the wrong transpose changes the observed dot product. */
export function linearObservations([first, second]: Float64Array): number[] {
  return [2 * first - second, -first + 3 * second, first + 4 * second];
}

/** Closed-form inverse of the first two rows. The third row remains an observation in the test. */
export function recoverLinearParameters([first, second]: Float64Array): number[] {
  return [(3 * first + second) / 5, (first + 2 * second) / 5];
}

export function applyLinearAdjoint([first, second, third]: Float64Array): number[] {
  return [2 * first - second + third, -first + 3 * second + 4 * third];
}

/** Expanded form of the half sum of squares of [2x-y+1.25, -x+3y-2.5]. */
export function quadraticObjective([first, second]: Float64Array): number {
  return (
    2.5 * first ** 2 - 5 * first * second + 5 * second ** 2 + 5 * first - 8.75 * second + 3.90625
  );
}

export function quadraticGradient([first, second]: Float64Array): number[] {
  return [5 * first - 5 * second + 5, -5 * first + 10 * second - 8.75];
}

export function exponentialDecay([rate]: Float64Array): number {
  return Math.exp(-rate);
}

/** Known multiplicative bias of the centered derivative of exp(-rate) at a symmetric step. */
export function exponentialCentralRelativeError(step: number): number {
  return Math.sinh(step) / step - 1;
}

/** Seed-indexed test fixture with binary-exact, independently calculable perturbations. */
export function sampleObservationPerturbation(seed: number, observationIndex: number): number {
  return ((seed % 7) + [1, -2, 4][observationIndex]) / 128;
}
