// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  computeLinearDensity,
  computePartialDecayTime,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  computeWaveImpedance,
  createStringPhysicalProperties,
  solveStringTension,
  STRING_MATERIALS
} from '../../src/physical-synthesis/string-physics';

test('computes ideal string frequency and inverts it into tension', () => {
  expect(computeStringFundamental(1, 100, 0.01)).toBe(50);
  expect(computeStringFundamental(0.5, 40, 0.001)).toBe(200);
  for (const frequency of [27.5, 110, 440, 2093]) {
    const tension = solveStringTension(frequency, 0.5, 0.001);
    expect(computeStringFundamental(0.5, tension, 0.001)).toBeCloseTo(frequency, 10);
  }
  expect(computeWaveImpedance(40, 0.001)).toBeCloseTo(0.2, 12);
});

test('computes cylindrical string stiffness, stretched partials and amplitude T60', () => {
  const properties = createStringPhysicalProperties({
    length: 0.8,
    tension: 100,
    frequency: 999,
    diameter: 0.001,
    material: 'steel'
  });
  expect(properties.tension).toBe(100);
  expect(properties.linearDensity).toBeCloseTo((Math.PI / 4) * 1e-6 * 7850, 12);
  const inharmonicity = (Math.PI ** 3 * 2e11 * 1e-12) / (64 * 100 * 0.8 ** 2);
  expect(computeStiffStringInharmonicity(properties)).toBeCloseTo(inharmonicity, 12);
  expect(computeStringPartialFrequency(100, inharmonicity, 8)).toBeCloseTo(
    800 * Math.sqrt(1 + 64 * inharmonicity),
    10
  );
  expect(
    computePartialDecayTime(
      {...properties, frequencyIndependentDecayRate: 2, frequencyDependentDecayCoefficient: 1e-6},
      1000
    )
  ).toBeCloseTo(Math.log(1000) / 3, 4);

  const nylon = createStringPhysicalProperties({
    length: 0.5,
    frequency: 220,
    diameter: 0.0007,
    material: 'nylon'
  });
  expect(nylon.linearDensity).toBe(computeLinearDensity(0.0007, STRING_MATERIALS.nylon.density));
  expect(computeStringFundamental(nylon.length, nylon.tension, nylon.linearDensity)).toBeCloseTo(
    220,
    10
  );
});
