// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeStringFrequencies,
  computeStringInharmonicity,
  createStringModalModel,
  MATERIALS,
  solveStringLengthForFrequency,
  solveStringTensionForFrequency
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {
  createLineSamples,
  expectModalModel,
  expectRelative,
  integrateLineModeProduct
} from './modal-test-helpers';

const IDEAL_STRING = {length: 0.65, tension: 70, linearDensity: 0.0004};
const STEEL_STRING = {length: 0.4, tension: 600, diameter: 0.001, material: MATERIALS.steel};

describe('pinned string', () => {
  test('matches the ideal fundamental and tunes tension and length', () => {
    const frequency = Math.sqrt(70 / 0.0004) / 1.3;
    expect(computeStringInharmonicity(IDEAL_STRING)).toBe(0);
    expect(Math.abs(computeStringFrequencies(IDEAL_STRING)[0] - frequency)).toBeLessThan(1e-9);
    expectRelative(solveStringTensionForFrequency({...IDEAL_STRING, frequency}), 70, 1e-12);
    expectRelative(solveStringLengthForFrequency({...IDEAL_STRING, frequency}), 0.65, 1e-12);
  });

  test('matches independent stiff-string partials and tunes the first partial', () => {
    const {diameter, material, length, tension} = STEEL_STRING;
    const area = Math.PI * (diameter / 2) ** 2;
    const secondMoment = (area * (diameter / 2) ** 2) / 4;
    const inharmonicity =
      ((Math.PI / length) ** 2 * material.youngsModulus * secondMoment) / tension;
    expectRelative(computeStringInharmonicity(STEEL_STRING), inharmonicity, 1e-12);
    const frequencies = computeStringFrequencies({...STEEL_STRING, modeCount: 12});
    for (let modeIndex = 0; modeIndex < frequencies.length; modeIndex++) {
      const waveNumber = ((modeIndex + 1) * Math.PI) / length;
      const angularFrequency = Math.sqrt(
        (tension * waveNumber ** 2 + material.youngsModulus * secondMoment * waveNumber ** 4) /
          (material.density * area)
      );
      expectRelative(frequencies[modeIndex], angularFrequency / (2 * Math.PI), 1e-12);
    }
    const frequency = frequencies[0];
    expectRelative(solveStringTensionForFrequency({...STEEL_STRING, frequency}), tension, 1e-12);
    expectRelative(solveStringLengthForFrequency({...STEEL_STRING, frequency}), length, 1e-12);
    expect(() => solveStringTensionForFrequency({...STEEL_STRING, frequency: 10})).toThrow(
      RangeError
    );
  });

  test('samples orthonormal modes and the analytical bridge forces', () => {
    const {length, tension, linearDensity} = IDEAL_STRING;
    const maximumFrequency = 1300;
    const model = createStringModalModel({
      ...IDEAL_STRING,
      maximumFrequency,
      vertexPositions: createLineSamples(length, 2049),
      displacementDirection: [0, 1, 0]
    });
    expectModalModel(model, maximumFrequency);
    expect(model.modeCount).toBe(4);
    expect(model.displacementDirections?.slice(0, 3)).toEqual(new Float32Array([0, 1, 0]));
    for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
      const norm = integrateLineModeProduct(model, modeIndex, modeIndex, length, linearDensity);
      expect(Math.abs(norm - 1)).toBeLessThan(1e-3);
      const force =
        (tension * Math.sqrt(2 / (linearDensity * length)) * (modeIndex + 1) * Math.PI) / length;
      expectRelative(model.radiationWeights[modeIndex], force, 1e-12);
      for (let otherIndex = 0; otherIndex < modeIndex; otherIndex++) {
        expect(
          Math.abs(integrateLineModeProduct(model, modeIndex, otherIndex, length, linearDensity))
        ).toBeLessThan(1e-3);
      }
    }
    expect(createStringModalModel(STEEL_STRING).dampingRatios[0]).toBe(
      MATERIALS.steel.lossFactor / 2
    );
  });

  test('includes the pinned stiff-string bending shear in the bridge force magnitude', () => {
    const {diameter, material, length, tension} = STEEL_STRING;
    const area = Math.PI * (diameter / 2) ** 2;
    const rigidity = (material.youngsModulus * area * (diameter / 2) ** 2) / 4;
    const amplitude = Math.sqrt(2 / (material.density * area * length));
    const model = createStringModalModel({...STEEL_STRING, modeCount: 12});
    for (let partial = 12; partial > 0; partial--) {
      const waveNumber = (partial * Math.PI) / length;
      const slope = amplitude * waveNumber * Math.cos(partial * Math.PI);
      const thirdDerivative = -slope * waveNumber ** 2;
      const expected = Math.abs(tension * slope - rigidity * thirdDerivative);
      if (partial === 12) {
        console.log(
          '12th partial bridge-force gain',
          model.radiationWeights[partial - 1],
          expected
        );
      }
      // Fletcher & Rossing, The Physics of Musical Instruments: T·y' − EI·y''' at a pinned end.
      // The tension-only result is already off by about 0.1% at the first partial.
      expectRelative(model.radiationWeights[partial - 1], expected, 1e-6);
    }
    expect(model).toHaveProperty('radiationWeightUnits', 'newton-per-modal-displacement');
  });
});
