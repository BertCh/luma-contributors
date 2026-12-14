// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeDampingRatios,
  computeDecayTime60,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface,
  createRectangularPlateModalModel,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test} from 'vitest';
import {expectRelative} from './modal-test-helpers';

test('converts all three damping laws to amplitude decay', () => {
  const frequencies = Float64Array.of(100, 200);
  const angularFrequency = 2 * Math.PI * frequencies[0];
  expect(computeDampingRatios(frequencies, {kind: 'loss-factor', lossFactor: 0.04})).toEqual(
    Float64Array.of(0.02, 0.02)
  );
  const rayleigh = computeDampingRatios(frequencies, {
    kind: 'rayleigh',
    massProportional: 4,
    stiffnessProportional: 1e-6
  });
  expectRelative(rayleigh[0], (4 + 1e-6 * angularFrequency ** 2) / (2 * angularFrequency), 1e-12);
  const decay = computeDampingRatios(frequencies, {
    kind: 'decay-rate',
    constantDecayRate: 0.5,
    quadraticDecayCoefficient: 2e-7
  });
  const amplitudeDecay = 0.5 + 2e-7 * angularFrequency ** 2;
  expectRelative(decay[0], amplitudeDecay / angularFrequency, 1e-12);
  expectRelative(Math.exp(-amplitudeDecay * computeDecayTime60(100, decay[0])), 0.001, 1e-12);
  expect(computeDecayTime60(100, 0)).toBe(Infinity);
  expect(computeDampingRatios(frequencies, {kind: 'loss-factor', lossFactor: -0.01})[0]).toBe(0);
  expect(computeDampingRatios(frequencies, {kind: 'loss-factor', lossFactor: 2})[0]).toBe(0.999);
});

test('matches the pure monopole and angle-averaged dipole of a two-point surface', () => {
  const angularFrequency = 2 * Math.PI * 100;
  const weights = computeRadiationWeightsFromSurface(
    {
      frequencies: Float64Array.of(100, 100),
      modeCount: 2,
      modeShapes: Float64Array.of(1, 1, 1, -1),
      // Translated points distinguish the centroid-relative dipole from an origin-relative one.
      samplePositions: Float64Array.of(9.75, 4, 2, 10.25, 4, 2),
      sampleAreas: Float64Array.of(0.2, 0.2)
    },
    {airDensity: 1.2, speedOfSound: 340, listenerDistance: 2}
  );
  const pressureScale = (1.2 * angularFrequency) / (8 * Math.PI);
  expectRelative(weights[0], pressureScale * 0.4, 1e-12);
  expectRelative(
    weights[1],
    (((pressureScale * angularFrequency) / 340) * 0.1) / Math.sqrt(3),
    1e-12
  );

  const projected = computeRadiationWeightsFromSurface({
    frequencies: Float64Array.of(100),
    modeCount: 1,
    modeShapes: Float32Array.of(1, 1),
    samplePositions: Float64Array.of(9.75, 4, 2, 10.25, 4, 2),
    sampleAreas: Float64Array.of(0.2, 0.2),
    sampleNormals: Float32Array.of(1, 0, 0, 1, 0, 0)
  });
  expect(projected[0]).toBe(0);
});

test('steel plate fundamental pressure per modal velocity matches the analytic sine integral', () => {
  const lengthX = 0.4;
  const lengthY = 0.3;
  const thickness = 0.004;
  const {steel} = MATERIALS;
  const model = createRectangularPlateModalModel({
    lengthX,
    lengthY,
    thickness,
    material: steel,
    modeCount: 1
  });
  const area = lengthX * lengthY;
  const volume = (((4 * area) / Math.PI ** 2) * 2) / Math.sqrt(steel.density * thickness * area);
  const rigidity = (steel.youngsModulus * thickness ** 3) / (12 * (1 - steel.poissonRatio ** 2));
  const angularFrequency =
    Math.PI ** 2 *
    (1 / lengthX ** 2 + 1 / lengthY ** 2) *
    Math.sqrt(rigidity / (steel.density * thickness));
  // Unbaffled compact simple source: one time derivative of the volume velocity.
  // 1% excludes the former pressure-per-displacement gain, larger by about 1,044.
  const expected = (1.204 * angularFrequency * volume) / (4 * Math.PI);
  console.log('steel plate pressure per modal velocity', model.radiationWeights[0], expected);
  expectRelative(model.radiationWeights[0], expected, 0.01);
});

test('compact radiation damping matches independently integrated monopole and dipole power', () => {
  const frequency = 80;
  const angularFrequency = 2 * Math.PI * frequency;
  const density = 1.18;
  const speed = 345;
  const distance = 3;
  const volume = 0.03;
  const dipole = 0.08;
  let meanPressureSquared = 0;
  const directionCount = 512;
  for (let directionIndex = 0; directionIndex < directionCount; directionIndex++) {
    const cosine = -1 + (2 * directionIndex + 1) / directionCount;
    // Unit modal displacement. The monopole and dipole pressures are in phase quadrature.
    const monopole = (density * angularFrequency ** 2 * volume) / (4 * Math.PI * distance);
    const directionalDipole =
      (density * angularFrequency ** 3 * dipole * cosine) / (4 * Math.PI * distance * speed);
    meanPressureSquared += (monopole ** 2 + directionalDipole ** 2) / (2 * directionCount);
  }
  const power = (4 * Math.PI * distance ** 2 * meanPressureSquared) / (density * speed);
  const storedEnergy = angularFrequency ** 2 / 2;
  const expected = power / (2 * storedEnergy * angularFrequency);
  const [actual] = computeRadiationDampingRatios(
    {
      frequencies: Float64Array.of(frequency),
      volumeDisplacements: Float64Array.of(volume),
      dipoleMoments: Float64Array.of(dipole)
    },
    {airDensity: density, speedOfSound: speed, listenerDistance: distance}
  );
  // About 10x the midpoint integration error. Excludes a missing time average or angle average.
  console.log('compact radiation damping', actual, expected);
  expectRelative(actual, expected, 0.00003);
});
