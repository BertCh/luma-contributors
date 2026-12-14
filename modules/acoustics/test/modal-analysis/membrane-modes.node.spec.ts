// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBesselJ,
  computeMembraneFrequencies,
  createMembraneModalModel,
  solveMembraneTensionForFrequency
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {createUnitQuadrature} from '../../src/modal-analysis/modal-sampling';
import {
  createDiskSamples,
  expectModalModel,
  expectRelative,
  integrateSurfaceModeProduct
} from './modal-test-helpers';

const MEMBRANE = {radius: 0.03, tension: 120, arealDensity: 0.3};

describe('fixed circular membrane', () => {
  test('orders the first four distinct tones and their degeneracies', () => {
    const distinct = computeMembraneFrequencies({
      ...MEMBRANE,
      modeCount: 4,
      includeDegenerateModes: false
    });
    const ratios = [1, 1.594, 2.136, 2.296];
    const fundamental =
      (2.404825557695773 * Math.sqrt(MEMBRANE.tension / MEMBRANE.arealDensity)) /
      (2 * Math.PI * MEMBRANE.radius);
    expectRelative(distinct.frequencies[0], fundamental, 1e-12);
    for (let modeIndex = 0; modeIndex < ratios.length; modeIndex++) {
      expectRelative(
        distinct.frequencies[modeIndex] / distinct.frequencies[0],
        ratios[modeIndex],
        1e-3
      );
    }
    const {frequencies, circularOrders, radialOrders} = computeMembraneFrequencies({
      ...MEMBRANE,
      modeCount: 6
    });
    expect(circularOrders).toEqual(Uint32Array.of(0, 1, 1, 2, 2, 0));
    expect(radialOrders).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 2));
    expect(frequencies[1]).toBe(frequencies[2]);
    expect(frequencies[3]).toBe(frequencies[4]);
  });

  test('applies added radiation mass to low modes and inverts the loaded fundamental', () => {
    const unloaded = computeMembraneFrequencies({...MEMBRANE, modeCount: 2}).frequencies;
    expect(unloaded).toEqual(
      computeMembraneFrequencies({...MEMBRANE, modeCount: 2, airLoading: false}).frequencies
    );
    const airDensity = 1.3;
    const airLoading = {airDensity};
    const loaded = computeMembraneFrequencies({...MEMBRANE, modeCount: 2, airLoading}).frequencies;
    const massRatio =
      1 + (airDensity * MEMBRANE.radius) / (MEMBRANE.arealDensity * 2.404825557695773);
    expectRelative(loaded[0], unloaded[0] / Math.sqrt(massRatio), 1e-12);
    expect(loaded[1] / unloaded[1]).toBeLessThan(1);
    expect(loaded[0] / unloaded[0]).toBeLessThan(loaded[1] / unloaded[1]);
    expect(loaded[1] / loaded[0]).toBeGreaterThan(unloaded[1] / unloaded[0]);
    expectRelative(
      solveMembraneTensionForFrequency({...MEMBRANE, airLoading, frequency: loaded[0]}),
      MEMBRANE.tension,
      1e-12
    );
  });

  test('recovers the (0,1) added mass from the static Rayleigh integral', () => {
    const airDensity = 1.204;
    const airLoading = {airDensity, model: 'baffled-mode'} as const;
    const options = {...MEMBRANE, modeCount: 1};
    const [unloaded] = computeMembraneFrequencies(options).frequencies;
    const [loaded] = computeMembraneFrequencies({...options, airLoading}).frequencies;
    const addedMass = MEMBRANE.arealDensity * ((unloaded / loaded) ** 2 - 1);
    const coefficient = integrateAxisymmetricRayleighMass();
    expectRelative(addedMass, airDensity * MEMBRANE.radius * coefficient, 1e-5);
    expectRelative(
      solveMembraneTensionForFrequency({...options, airLoading, frequency: loaded}),
      MEMBRANE.tension,
      1e-12
    );
  });

  test('mass-normalizes both angular orientations and radiates independently of display vertices', () => {
    const {positions, areas} = createDiskSamples(MEMBRANE.radius);
    const fundamental = computeMembraneFrequencies({...MEMBRANE, modeCount: 1}).frequencies[0];
    const maximumFrequency = 1.7 * fundamental;
    const model = createMembraneModalModel({
      ...MEMBRANE,
      maximumFrequency,
      vertexPositions: positions
    });
    expectModalModel(model, maximumFrequency);
    expect(model.modeCount).toBe(3);
    for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
      const norm = integrateSurfaceModeProduct(
        model,
        areas,
        modeIndex,
        modeIndex,
        MEMBRANE.arealDensity
      );
      expect(Math.abs(norm - 1)).toBeLessThan(1e-3);
    }
    expect(
      Math.abs(integrateSurfaceModeProduct(model, areas, 1, 2, MEMBRANE.arealDensity))
    ).toBeLessThan(1e-3);
    expect(model.modeShapes[1]).toBeGreaterThan(0);
    expect(Math.abs(model.modeShapes[2])).toBeLessThan(1e-8);
    expect(model.radiationWeights[0]).toBeGreaterThan(model.radiationWeights[1]);
    expectRelative(model.radiationWeights[1], model.radiationWeights[2], 1e-12);
    // Plumbing check: changing the display mesh must leave the radiation quadrature invariant.
    expect(createMembraneModalModel({...MEMBRANE, maximumFrequency}).radiationWeights).toEqual(
      model.radiationWeights
    );
  });
});

function integrateAxisymmetricRayleighMass(): number {
  const fundamentalRoot = 2.404825557695773;
  const {nodes, weights} = createUnitQuadrature(32);
  const angularCount = 128;
  let mass = 0;
  let norm = 0;
  // Integrate the unit-disk Rayleigh kernel directly in real space. Around
  // each field point the polar Jacobian cancels the 1/distance singularity.
  for (let radialIndex = 0; radialIndex < nodes.length; radialIndex++) {
    const radius = nodes[radialIndex];
    const shape = computeBesselJ(0, fundamentalRoot * radius);
    let potential = 0;
    for (let angleIndex = 0; angleIndex < angularCount; angleIndex++) {
      const angle = (2 * Math.PI * angleIndex) / angularCount;
      const projection = radius * Math.cos(angle);
      const rayLength = Math.sqrt(1 - radius ** 2 + projection ** 2) - projection;
      for (let rayIndex = 0; rayIndex < nodes.length; rayIndex++) {
        const distance = nodes[rayIndex] * rayLength;
        const sourceRadius = Math.sqrt(radius ** 2 + distance ** 2 + 2 * distance * projection);
        potential +=
          rayLength * weights[rayIndex] * computeBesselJ(0, fundamentalRoot * sourceRadius);
      }
    }
    mass += weights[radialIndex] * radius * shape * (potential / angularCount);
    norm += weights[radialIndex] * radius * shape ** 2;
  }
  return mass / norm;
}
