// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createMembraneModalModel,
  createRectangularPlateModalModel,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test} from 'vitest';

test('membrane radiation damping is largest for the monopole (0,1) mode and can be disabled', () => {
  const options = {radius: 0.33, tension: 4000, arealDensity: 0.26, modeCount: 6};
  const withRadiation = createMembraneModalModel(options);
  const withoutRadiation = createMembraneModalModel({...options, includeRadiationDamping: false});
  const radiationRatios = withRadiation.dampingRatios.map(
    (ratio, modeIndex) => ratio - withoutRadiation.dampingRatios[modeIndex]
  );
  // Mode 0 is (0,1), a monopole; modes 1 and 2 are the (1,1) dipole pair.
  expect(radiationRatios[0]).toBeGreaterThan(0);
  expect(radiationRatios[0]).toBeGreaterThan(radiationRatios[1]);
  expect(withoutRadiation.frequencies).toEqual(withRadiation.frequencies);
});

test('rectangular plate radiation damping is non-negative and adds to the loss factor', () => {
  const options = {lengthX: 0.4, lengthY: 0.3, thickness: 0.002, material: MATERIALS.steel};
  const withRadiation = createRectangularPlateModalModel(options);
  const withoutRadiation = createRectangularPlateModalModel({
    ...options,
    includeRadiationDamping: false
  });
  for (let modeIndex = 0; modeIndex < withRadiation.modeCount; modeIndex++) {
    expect(withoutRadiation.dampingRatios[modeIndex]).toBeCloseTo(
      MATERIALS.steel.lossFactor / 2,
      12
    );
    expect(withRadiation.dampingRatios[modeIndex]).toBeGreaterThanOrEqual(
      withoutRadiation.dampingRatios[modeIndex]
    );
  }
  // The (1,1) mode has net volume displacement and radiates more than the (2,1) mode.
  expect(withRadiation.dampingRatios[0] - withoutRadiation.dampingRatios[0]).toBeGreaterThan(
    withRadiation.dampingRatios[1] - withoutRadiation.dampingRatios[1]
  );
});
