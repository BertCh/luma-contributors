// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBarFrequencies,
  computeBeamCharacteristicRoots,
  createBarModalModel,
  MATERIALS,
  solveBarLengthForFrequency,
  solveBarThicknessForFrequency
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {
  createLineSamples,
  expectModalModel,
  expectRelative,
  integrateLineModeProduct
} from './modal-test-helpers';

const ALUMINIUM_BAR = {length: 0.42, width: 0.041, thickness: 0.01, material: MATERIALS.aluminium};

describe('Euler–Bernoulli bars', () => {
  test('matches known roots and first bending-frequency ratios', () => {
    const freeRoots = computeBeamCharacteristicRoots('free-free', 3);
    const referenceRoots = [4.730040745, 7.853204624, 10.99560784];
    for (let modeIndex = 0; modeIndex < freeRoots.length; modeIndex++) {
      expect(Math.abs(freeRoots[modeIndex] - referenceRoots[modeIndex])).toBeLessThan(1e-8);
    }
    expect(computeBeamCharacteristicRoots('clamped-clamped', 3)).toEqual(freeRoots);
    expect(computeBeamCharacteristicRoots('pinned-pinned', 2)).toEqual(
      new Float64Array([Math.PI, 2 * Math.PI])
    );
    expect(
      Math.abs(computeBeamCharacteristicRoots('clamped-free', 1)[0] - 1.875104069)
    ).toBeLessThan(1e-8);

    const [first, second, third] = computeBarFrequencies(ALUMINIUM_BAR);
    expectRelative(second / first, 2.756, 1e-3);
    expectRelative(third / first, 5.404, 1e-3);
    const [cantileverFirst, cantileverSecond] = computeBarFrequencies({
      ...ALUMINIUM_BAR,
      boundary: 'clamped-free'
    });
    expectRelative(cantileverSecond / cantileverFirst, 6.267, 1e-3);
  });

  test('matches the absolute free-free frequency and tunes length and thickness', () => {
    const {length, width, thickness, material} = ALUMINIUM_BAR;
    const crossSection = width * thickness;
    const secondMoment = (width * thickness ** 3) / 12;
    const expected =
      ((4.730040745 / length) ** 2 *
        Math.sqrt((material.youngsModulus * secondMoment) / (material.density * crossSection))) /
      (2 * Math.PI);
    const [frequency] = computeBarFrequencies(ALUMINIUM_BAR);
    expectRelative(frequency, expected, 1e-8);
    expectRelative(solveBarLengthForFrequency({...ALUMINIUM_BAR, frequency}), length, 1e-12);
    expectRelative(solveBarThicknessForFrequency({...ALUMINIUM_BAR, frequency}), thickness, 1e-12);
  });

  test.each([
    'free-free',
    'clamped-free',
    'clamped-clamped',
    'pinned-pinned'
  ] as const)('uses stable orthonormal shapes through mode 30 for %s', boundary => {
    const {length, width, thickness, material} = ALUMINIUM_BAR;
    const options = {...ALUMINIUM_BAR, boundary, modeCount: 31};
    const maximumFrequency = computeBarFrequencies(options)[29];
    const model = createBarModalModel({
      ...options,
      maximumFrequency,
      vertexPositions: createLineSamples(length, 3201)
    });
    expectModalModel(model, maximumFrequency);
    expect(model.modeCount).toBe(30);
    const linearDensity = material.density * width * thickness;
    for (const modeIndex of [0, 4, 19, 29]) {
      const norm = integrateLineModeProduct(model, modeIndex, modeIndex, length, linearDensity);
      expect(Math.abs(norm - 1)).toBeLessThan(1e-3);
    }
    for (let modeIndex = 0; modeIndex < 10; modeIndex++) {
      for (let otherIndex = 0; otherIndex < modeIndex; otherIndex++) {
        expect(
          Math.abs(integrateLineModeProduct(model, modeIndex, otherIndex, length, linearDensity))
        ).toBeLessThan(1e-3);
      }
    }
    if (boundary !== 'free-free') {
      expect(Math.abs(model.modeShapes[0])).toBeLessThan(1e-6);
    }
    if (boundary === 'clamped-clamped' || boundary === 'pinned-pinned') {
      expect(Math.abs(model.modeShapes[(model.vertexCount - 1) * model.modeCount])).toBeLessThan(
        1e-6
      );
    }
  });
});
