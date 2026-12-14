// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {buildInstrumentModalSystem} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import type {
  MarimbaParameters,
  ResolvedInstrumentParameters
} from '../../../src/modal-analysis/instrument-geometry/instrument-geometry-types';
import {
  createCoupledModalSystem,
  computeCoupledListenerCoefficients
} from '../../../src/modal-analysis/structural-acoustic/coupled-modal-system';
import {AIR_AT_20_CELSIUS} from '../../../src/modal-analysis/structural-acoustic/structural-acoustic-types';

test('tunes the first air-column mode and measures the centre-strike resonator gain', () => {
  const parameters = {kind: 'marimba-bar', tubeLength: 'tuned'} as const;
  const tuned = buildInstrumentModalSystem(parameters);
  const {gap, length, thickness, material} =
    tuned.parameters as ResolvedInstrumentParameters<MarimbaParameters>;
  const tubeLength =
    -Math.min(...tuned.fluids[0].mesh.nodePositions.filter((_, index) => index % 3 === 2)) - gap;
  const detuned = buildInstrumentModalSystem({...parameters, tubeLength: 1.3 * tubeLength});
  const bare = createCoupledModalSystem({parts: tuned.parts, fluids: [], interfaces: []});
  const fundamental = tuned.parts[0].modal.frequencies[0];
  // Euler–Bernoulli's first elastic free-free root, cross-section inertia/mass = t²/12.
  const beamFrequency =
    (((4.730040745 / length) ** 2 * thickness) / (2 * Math.PI)) *
    Math.sqrt(material.youngsModulus / (12 * material.density));
  const tubeFrequency = tuned.fluids[0].frequencies[0];
  const near = tuned.system.frequencies.filter(
    frequency => Math.abs(frequency / fundamental - 1) < 0.1
  );
  const modal = tuned.parts[0].modal;
  const [strikeX, strikeY, strikeZ] = tuned.excitationPoints[0].position;
  // Geometry puts the mallet at a top surface vertex. A unit vertical impulse projects
  // onto the mass-normalized modal z velocity at that vertex.
  const vertex = Array.from({length: modal.vertexCount}, (_, index) => index).find(
    index =>
      Math.hypot(
        modal.vertexPositions[3 * index] - strikeX,
        modal.vertexPositions[3 * index + 1] - strikeY,
        modal.vertexPositions[3 * index + 2] - strikeZ
      ) < 1e-7
  );
  expect(vertex).toBeDefined();

  function computePeakLevel(system: typeof tuned.system): number {
    // Sum single-mode resonant envelopes using the compact simple-source layer
    // through the quadrupole. For the ideally symmetric bare bar, the vertical
    // bending mode's normal flow is odd across the thickness midplane and even
    // along the length and width. Each second-moment integrand is then odd
    // about at least one midplane, so opposite faces can cancel.
    const coefficients = computeCoupledListenerCoefficients(system, tuned.listener);
    let level = 0;
    for (let mode = 0; mode < system.modeCount; mode++) {
      const frequency = system.frequencies[mode];
      if (Math.abs(frequency / fundamental - 1) >= 0.1) continue;
      const projection = [0, 1].map(phase => {
        let value = 0;
        for (let structuralMode = 0; structuralMode < modal.modeCount; structuralMode++) {
          value +=
            modal.modeShapeVectors![3 * (vertex! * modal.modeCount + structuralMode) + 2] *
            system.modeStateVectors[(2 * mode + phase) * system.stateSize + structuralMode];
        }
        return value;
      });
      level +=
        (Math.hypot(...projection) *
          Math.hypot(coefficients[2 * mode], coefficients[2 * mode + 1])) /
        (4 * Math.PI * system.dampingRatios[mode] * frequency);
    }
    return level;
  }

  const bareLevel = computePeakLevel(bare);
  const {centroid, volumeVelocities, dipoleMoments} = bare.radiation;
  const previousBareLevel = computePeakLevel({
    ...bare,
    radiation: {centroid, volumeVelocities, dipoleMoments}
  });
  const tunedBoost = 20 * Math.log10(computePeakLevel(tuned.system) / bareLevel);
  const detunedBoost = 20 * Math.log10(computePeakLevel(detuned.system) / bareLevel);
  console.log({
    fundamental,
    beamFrequency,
    tubeFrequency,
    tubeLength,
    pair: [...near],
    barHalfLengthPhase: (Math.PI * fundamental * length) / AIR_AT_20_CELSIUS.soundSpeed,
    bareLevel,
    bareQuadrupoleChangeDecibels: 20 * Math.log10(bareLevel / previousBareLevel),
    tunedBoost,
    detunedBoost,
    eigenSolveSeconds: [
      tuned.parts[0].statistics.eigenSolveSeconds,
      tuned.fluids[0].statistics.eigenSolveSeconds
    ],
    ...tuned.degreeCounts,
    ...tuned.timings
  });
  expect(Math.abs(fundamental / beamFrequency - 1)).toBeLessThan(0.03);
  expect(Math.abs(tubeFrequency / fundamental - 1)).toBeLessThan(0.005);
  expect(near).toHaveLength(2);
  expect(tunedBoost).toBeGreaterThan(0);
  expect(detunedBoost).toBeLessThan(tunedBoost);
  expect(tuned.timings.totalSeconds).toBeLessThan(8);
}, 25000);
