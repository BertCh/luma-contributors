// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  computeAccelerationRadiationWeights,
  computeModalRadiatedPressure
} from '../../src/modal-analysis/acceleration-radiation';
import {computeBoxedPlateRadiationWeights} from '../../src/modal-analysis/radiation';

const AIR_DENSITY = 1.204;
const SPEED_OF_SOUND = 343;

// One compact piston mode: a circular disc of radius a, uniform shape 1 (unit-mass coordinate).
function createPistonMode(radius: number, modeFrequency: number) {
  const ringCount = 24;
  const sectorCount = 48;
  const positions: number[] = [];
  const areas: number[] = [];
  for (let ring = 0; ring < ringCount; ring++) {
    const inner = (radius * ring) / ringCount;
    const outer = (radius * (ring + 1)) / ringCount;
    for (let sector = 0; sector < sectorCount; sector++) {
      const angle = (2 * Math.PI * (sector + 0.5)) / sectorCount;
      const middle = (inner + outer) / 2;
      positions.push(middle * Math.cos(angle), middle * Math.sin(angle), 0);
      areas.push((Math.PI * (outer ** 2 - inner ** 2)) / sectorCount);
    }
  }
  const sampleAreas = Float64Array.from(areas);
  const frequencies = Float64Array.of(modeFrequency);
  const velocityWeights = computeBoxedPlateRadiationWeights(
    {
      frequencies,
      modeCount: 1,
      modeShapes: new Float64Array(sampleAreas.length).fill(1),
      samplePositions: Float64Array.from(positions),
      sampleAreas
    },
    {airDensity: AIR_DENSITY, speedOfSound: SPEED_OF_SOUND}
  );
  const area = sampleAreas.reduce((sum, value) => sum + value, 0);
  return {frequencies, velocityWeights, area};
}

// Steady-state forced response of one mode, q = Q sin(ωt): q̇ = ωQ cos(ωt), q̈ = −ω²Q sin(ωt).
function driveMode(driveFrequency: number, amplitude: number, sampleCount: number) {
  const angularFrequency = 2 * Math.PI * driveFrequency;
  const velocities = new Float64Array(sampleCount);
  const accelerations = new Float64Array(sampleCount);
  for (let sample = 0; sample < sampleCount; sample++) {
    const phase = (2 * Math.PI * sample) / sampleCount;
    velocities[sample] = angularFrequency * amplitude * Math.cos(phase);
    accelerations[sample] = -(angularFrequency ** 2) * amplitude * Math.sin(phase);
  }
  return {velocities, accelerations};
}

const peak = (values: Float64Array) =>
  values.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0);

test('sub-resonant drive: the acceleration form radiates f/f_mode of the velocity form and matches the compact source integral', () => {
  const radius = 0.01;
  const modeFrequency = 400;
  const {frequencies, velocityWeights, area} = createPistonMode(radius, modeFrequency);
  for (const driveFrequency of [50, 100, 200, 400]) {
    const {velocities, accelerations} = driveMode(driveFrequency, 1e-3, 256);
    const input = {
      frequencies,
      velocityWeights,
      modalVelocities: velocities,
      modalAccelerations: accelerations
    };
    const velocityPressure = peak(
      computeModalRadiatedPressure({...input, formulation: 'velocity'})
    );
    const accelerationPressure = peak(
      computeModalRadiatedPressure({...input, formulation: 'acceleration'})
    );
    // Compact simple source on a closed box, 1 m away: p = ρ/(4πr) ∫ a dS, |a| = ω²Q.
    const reference = (AIR_DENSITY * area * peak(accelerations)) / (4 * Math.PI);
    const ratio = accelerationPressure / velocityPressure;
    console.log({
      driveFrequency,
      ratio,
      expected: driveFrequency / modeFrequency,
      accelerationToReference: accelerationPressure / reference
    });
    expect(Math.abs(ratio / (driveFrequency / modeFrequency) - 1)).toBeLessThan(1e-12);
    // ka = 0.073 at 400 Hz: the finite-size correction is below 1e-3.
    expect(Math.abs(accelerationPressure / reference - 1)).toBeLessThan(1e-3);
  }
});

test('acceleration weights are the velocity weights divided by the angular mode frequency', () => {
  const weights = computeAccelerationRadiationWeights(
    Float64Array.of(0, 100, 1000),
    Float64Array.of(3, 2, 5)
  );
  expect(Array.from(weights)).toEqual([0, 2 / (2 * Math.PI * 100), 5 / (2 * Math.PI * 1000)]);
});
