// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createBarModalModel} from '../../src/modal-analysis/bar-modes';
import {createBeamModalModel} from '../../src/modal-analysis/finite-element/beam-modal-model';
import {MATERIALS} from '../../src/modal-analysis/materials';
import {createCircularPlateModalModel} from '../../src/modal-analysis/plate-modes';
import {computeThinBodyRadiationWeights} from '../../src/modal-analysis/index';

test('matches the compact far-field pressure of a rigid strip translating normally', () => {
  const width = 0.08;
  const length = 1.2;
  const frequency = 2;
  const listenerDistance = 5;
  const airDensity = 1.18;
  const speedOfSound = 340;
  const sampleCount = 40;
  const samplePositions = new Float64Array(3 * sampleCount);
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    samplePositions[3 * sampleIndex] = length * ((sampleIndex + 0.5) / sampleCount - 0.5);
  }
  const surface = {
    frequencies: Float64Array.of(frequency),
    modeCount: 1,
    modeShapes: new Float64Array(sampleCount).fill(1),
    samplePositions,
    sampleAreas: new Float64Array(sampleCount).fill((width * length) / sampleCount),
    stripWidth: width
  };
  const options = {listenerDistance, airDensity, speedOfSound};
  const actual = computeThinBodyRadiationWeights(surface, options)[0];
  // Lamb, Hydrodynamics (6th ed.), §71, transverse translation of a flat strip. The total
  // force is the independently known added mass times acceleration. A point force
  // gives cos(theta) directivity, with spherical mean cos²(theta) = 1/3.
  const addedMass = (airDensity * Math.PI * width ** 2 * length) / 4;
  const angularFrequency = 2 * Math.PI * frequency;
  const wavenumber = angularFrequency / speedOfSound;
  const reference =
    (addedMass * angularFrequency * wavenumber) / (4 * Math.PI * listenerDistance * Math.sqrt(3));
  console.log({actual, reference, relativeError: actual / reference - 1});
  // 0.02% covers the omitted finite-length phase and excludes a one-sided
  // monopole, single-fluid-face added mass, or axial peak pressure.
  expect(Math.abs(actual / reference - 1)).toBeLessThan(0.0002);
});

test('retains the propagation phase and its interference in the angular mean power', () => {
  const separation = 0.6;
  const width = 0.03;
  const area = 0.004;
  const airDensity = 1.2;
  const speedOfSound = 343;
  const angularFrequency = (Math.PI * speedOfSound) / separation;
  const wavenumber = angularFrequency / speedOfSound;
  const surface = {
    frequencies: Float64Array.of(angularFrequency / (2 * Math.PI)),
    modeCount: 1,
    modeShapes: Float64Array.of(1, -1),
    sampleAreas: Float64Array.of(area, area),
    samplePositions: Float64Array.of(-separation / 2, 0, 0, separation / 2, 0, 0),
    stripWidth: width
  };
  const actual = computeThinBodyRadiationWeights(surface, {airDensity, speedOfSound})[0];
  const pointPressure = (airDensity * width * area * angularFrequency * wavenumber) / 16;
  // At kd = π, the cross term for two parallel broadside point dipoles is
  // <directionZ² cos(π directionX)> = 1/π² (integrate the spherical plane wave twice).
  const reference = pointPressure * Math.sqrt(2 / 3 - 2 / Math.PI ** 2);
  console.log({actual, reference, relativeError: actual / reference - 1});
  // The closed form resolves quadrature error and excludes dropping phase (zero),
  // incoherent addition (+20%), or retaining only the compact first moment.
  expect(Math.abs(actual / reference - 1)).toBeLessThan(3e-15);
});

test('predicts the compact fundamental of analytical and finite-element pinned bars', () => {
  const length = 1.2;
  const width = 0.04;
  const thickness = 0.001;
  const material = MATERIALS.steel;
  const bar = {
    length,
    width,
    thickness,
    material,
    boundary: 'pinned-pinned' as const,
    modeCount: 1,
    radiationModel: 'thin-body-dipole' as const
  };
  const analyticModel = createBarModalModel(bar);
  const finiteElementModel = createBeamModalModel({...bar, section: () => ({width, thickness})});
  // A pinned uniform beam has φ = sqrt(2/M) sin(πx/L). The compact force comes
  // from the exact integral 2L/π of the sine and Lamb's strip added mass.
  const mass = material.density * length * width * thickness;
  const angularFrequency =
    (Math.PI / length) ** 2 *
    thickness *
    Math.sqrt(material.youngsModulus / (12 * material.density));
  const reference =
    (1.204 * width ** 2 * angularFrequency ** 2 * Math.sqrt(2 / mass) * 2 * length) /
    (16 * Math.PI * 343 * Math.sqrt(3));
  const relativeErrors = [analyticModel, finiteElementModel].map(
    model => model.radiationWeights[0] / reference - 1
  );
  console.log({reference, relativeErrors});
  // Excludes a one-face pressure jump and a compact monopole. Finite acoustic phase
  // makes the distributed strip slightly quieter than the point-dipole reference.
  expect(Math.max(...relativeErrors.map(Math.abs))).toBeLessThan(6e-5);
});

test('loses the compact dipole power from a pinned bar with zero material damping', () => {
  const length = 1.2;
  const width = 0.04;
  const thickness = 0.001;
  const material = MATERIALS.steel;
  const model = createBarModalModel({
    length,
    width,
    thickness,
    material,
    boundary: 'pinned-pinned',
    modeCount: 1,
    radiationModel: 'thin-body-dipole',
    damping: {kind: 'loss-factor', lossFactor: 0}
  });
  // The outgoing compact point-force solution radiates F²k²/(24πρc) for
  // peak force F. Divide by ω to get the loss ratio of a mode with unit
  // peak velocity and unit mass (total energy 1/2).
  const airDensity = 1.204;
  const soundSpeed = 343;
  const angularFrequency = 2 * Math.PI * model.frequencies[0];
  const wavenumber = angularFrequency / soundSpeed;
  const mass = material.density * length * width * thickness;
  const force = (airDensity * width ** 2 * length * angularFrequency * Math.sqrt(2 / mass)) / 2;
  const reference =
    (force * wavenumber) ** 2 / (24 * Math.PI * airDensity * soundSpeed * angularFrequency);
  const relativeError = model.dampingRatios[0] / reference - 1;
  console.log({dampingRatio: model.dampingRatios[0], reference, relativeError});
  // The bound covers the small finite-phase correction to the compact reference
  // and excludes treating peak pressure as time-RMS (doubling the power).
  expect(Math.abs(relativeError)).toBeLessThan(0.00012);
});

test('predicts the compact pressure of a clamped circular plate via rigid-disk reciprocity', () => {
  const radius = 0.25;
  const count = 512;
  const vertexPositions = new Float32Array(3 * count);
  for (let index = 0; index < count; index++) {
    vertexPositions[3 * index] = (radius * (index + 0.5)) / count;
  }
  const options = {
    radius,
    thickness: 0.0001,
    material: MATERIALS.steel,
    modeCount: 1,
    boundary: 'clamped' as const,
    vertexPositions,
    radiationModel: 'thin-body-dipole' as const
  };
  const model = createCircularPlateModalModel(options);
  const angularFrequency = 2 * Math.PI * model.frequencies[0];
  let forcePerAcceleration = 0;
  for (let index = 0; index < count; index++) {
    const sampleRadius = vertexPositions[3 * index];
    // Lamb, Hydrodynamics §108: compact disk translating uniformly has added mass
    // 8ρa³/3 with elliptical jump (4ρ/π)√(a²−r²). Reciprocity of potential flow
    // gives the total force for a flexible disk by weighting that rigid-disk
    // solution by the clamped mode velocity.
    forcePerAcceleration +=
      (8 *
        1.204 *
        sampleRadius *
        Math.sqrt(radius ** 2 - sampleRadius ** 2) *
        model.modeShapes[index] *
        radius) /
      count;
  }
  const reference =
    (forcePerAcceleration * angularFrequency ** 2) / (343 * 4 * Math.PI * Math.sqrt(3));
  const relativeError = model.radiationWeights[0] / reference - 1;
  console.log({weight: model.radiationWeights[0], reference, relativeError});
  // Allows panel quadrature and the stair-stepped disk edge; excludes half the
  // jump, the unweighted mean loading, and one-sided monopole radiation.
  expect(Math.abs(relativeError)).toBeLessThan(0.1);
});
