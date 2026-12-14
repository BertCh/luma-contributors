// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {computeBeamFrequencies} from '../../src/modal-analysis/finite-element/beam-modal-model';
import {MATERIALS} from '../../src/modal-analysis/materials';

const MATERIAL = MATERIALS.steel;
const SHEAR_MODULUS = MATERIAL.youngsModulus / (2 * (1 + MATERIAL.poissonRatio));
const TIMOSHENKO = {beamTheory: 'timoshenko'} as const;

test.each([
  5, 10, 20, 30
])('uniform Timoshenko beams at L/h = %s match continuum frequencies', slenderness => {
  const section = () => ({width: 0.02, thickness: 1 / slenderness});
  const options = {length: 1, section, material: MATERIAL, modeCount: 3, ...TIMOSHENKO};
  const rotaryRatio = 1 / (12 * slenderness ** 2);
  const shearRatio = (rotaryRatio * MATERIAL.youngsModulus) / ((5 / 6) * SHEAR_MODULUS);
  const frequencyScale =
    Math.sqrt((rotaryRatio * MATERIAL.youngsModulus) / MATERIAL.density) / (2 * Math.PI);
  const maximumErrors: number[] = [];
  for (const boundary of ['pinned-pinned', 'free-free'] as const) {
    const frequencies = computeBeamFrequencies({...options, boundary});
    const expected = Array.from(
      {length: 3},
      (_, mode) =>
        frequencyScale *
        Math.sqrt(
          boundary === 'pinned-pinned'
            ? computePinnedEigenvalue(mode + 1, shearRatio, rotaryRatio)
            : computeFreeEigenvalue(mode, shearRatio, rotaryRatio)
        )
    );
    const errors = frequencies.map((frequency, mode) => 100 * (frequency / expected[mode] - 1));
    console.log({slenderness, boundary, errorsPercent: [...errors]});
    // A 0.1% bound excludes Euler–Bernoulli even at L/h = 30 (0.3% low-mode correction).
    maximumErrors.push(Math.max(...errors.map(Math.abs)));
  }
  expect(Math.max(...maximumErrors)).toBeLessThan(0.1);
});

test('approaches the pinned Euler–Bernoulli spectrum as shear compliance and rotary inertia vanish', () => {
  const thickness = 0.002;
  const frequencies = computeBeamFrequencies({
    length: 1,
    section: () => ({width: 0.02, thickness}),
    material: {...MATERIAL, shearModulus: SHEAR_MODULUS * 1e6},
    boundary: 'pinned-pinned',
    modeCount: 3,
    ...TIMOSHENKO
  });
  for (let mode = 0; mode < frequencies.length; mode++) {
    const expected =
      (((mode + 1) * Math.PI) ** 2 *
        thickness *
        Math.sqrt(MATERIAL.youngsModulus / (12 * MATERIAL.density))) /
      (2 * Math.PI);
    // At n=3, finite rotary inertia alone lowers frequency by about 15 ppm.
    expect(Math.abs(frequencies[mode] / expected - 1)).toBeLessThan(0.00015);
  }
});

function computePinnedEigenvalue(order: number, shearRatio: number, rotaryRatio: number): number {
  // Separation of variables with w ∝ sin(nπx/L), θ ∝ cos(nπx/L).
  const wavenumber = order * Math.PI;
  const linear = 1 + (shearRatio + rotaryRatio) * wavenumber ** 2;
  return (
    (2 * wavenumber ** 4) /
    (linear + Math.sqrt(linear ** 2 - 4 * shearRatio * rotaryRatio * wavenumber ** 4))
  );
}

function computeFreeEigenvalue(mode: number, shearRatio: number, rotaryRatio: number): number {
  // Exact undamped Timoshenko field equations, using the free-end zero shear and moment
  // determinant (T. C. Huang, J. Appl. Mech. 28, 579–584, 1961).
  // Take a sine/cosine and a sinh/cosh with the same parity about the beam centre.
  function determinant(eigenvalue: number): number {
    const sum = eigenvalue * (shearRatio + rotaryRatio);
    const discriminant = Math.sqrt(eigenvalue * (4 + eigenvalue * (shearRatio - rotaryRatio) ** 2));
    const exponential = Math.sqrt((discriminant - sum) / 2);
    const oscillatory = Math.sqrt((discriminant + sum) / 2);
    const shearTerm = shearRatio * eigenvalue;
    const sine = Math.sin(oscillatory / 2);
    const cosine = Math.cos(oscillatory / 2);
    const hyperbolicTangent = Math.tanh(exponential / 2);
    const oscillatoryMoment = shearTerm - oscillatory ** 2;
    const exponentialMoment = shearTerm + exponential ** 2;
    return mode % 2 === 0
      ? (oscillatoryMoment * cosine * hyperbolicTangent) / exponential -
          (exponentialMoment * sine) / oscillatory
      : (oscillatoryMoment * sine) / exponential +
          (exponentialMoment * hyperbolicTangent * cosine) / oscillatory;
  }
  // Below the shear cutoff the even and odd elastic roots alternate.
  let lower = 1;
  for (let index = 0; index <= Math.floor(mode / 2); index++) {
    let upper = lower + 1;
    while (Math.sign(determinant(upper)) === Math.sign(determinant(lower))) {
      lower = upper;
      upper += 1;
      if (upper >= 1 / (shearRatio * rotaryRatio))
        throw new Error('No elastic root below the shear cutoff');
    }
    for (let iteration = 0; iteration < 40; iteration++) {
      const middle = (lower + upper) / 2;
      if (Math.sign(determinant(lower)) === Math.sign(determinant(middle))) lower = middle;
      else upper = middle;
    }
    if (index === Math.floor(mode / 2)) return (lower + upper) / 2;
    lower = upper + 1;
  }
  throw new Error('No free beam root');
}
