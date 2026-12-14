// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type BeamModalOptions,
  computeBarFrequencies,
  computeBeamElementMatrices,
  computeDampingRatios,
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  createBarModalModel,
  createBeamModalModel,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';
import {createLineSamples, expectRelative, integrateLineModeProduct} from './modal-test-helpers';

const BAR = {
  length: 0.4,
  width: 0.06,
  thickness: 0.02,
  material: MATERIALS['wood-rosewood'],
  modeCount: 3
};
const BEAM = {...BAR, section: () => ({width: BAR.width, thickness: BAR.thickness})};

describe('Hermite beam FEM', () => {
  test('reproduces uniform stiffness and consistent mass and integrates a variable section', () => {
    const length = 0.08;
    const {material, width, thickness} = BAR;
    const section = () => ({width, thickness});
    const {stiffness, mass} = computeBeamElementMatrices(0, length, material, section);
    const stiffnessScale = (material.youngsModulus * width * thickness ** 3) / (12 * length ** 3);
    const massScale = (material.density * width * thickness * length) / 420;
    const stiffnessReference = [
      12,
      6 * length,
      -12,
      6 * length,
      6 * length,
      4 * length ** 2,
      -6 * length,
      2 * length ** 2,
      -12,
      -6 * length,
      12,
      -6 * length,
      6 * length,
      2 * length ** 2,
      -6 * length,
      4 * length ** 2
    ];
    const massReference = [
      156,
      22 * length,
      54,
      -13 * length,
      22 * length,
      4 * length ** 2,
      13 * length,
      -3 * length ** 2,
      54,
      13 * length,
      156,
      -22 * length,
      -13 * length,
      -3 * length ** 2,
      -22 * length,
      4 * length ** 2
    ];
    for (let entry = 0; entry < stiffness.length; entry++) {
      expectRelative(stiffness[entry], stiffnessReference[entry] * stiffnessScale, 1e-12);
      expectRelative(mass[entry], massReference[entry] * massScale, 1e-12);
    }
    const varying = computeBeamElementMatrices(0, length, material, position => ({
      width,
      thickness: thickness * (1 + position / length)
    }));
    // Constant curvature with nodal displacement interpolating w=x²/2; rigid translation
    // samples the total mass. The exact integrals involve the cubic and linear thickness laws.
    const curvatureDegrees = [0, 0, length ** 2 / 2, length];
    const translationDegrees = [1, 0, 1, 0];
    function evaluateQuadratic(matrix: Float64Array, vector: number[]): number {
      return matrix.reduce(
        (sum, value, index) => sum + value * vector[Math.floor(index / 4)] * vector[index % 4],
        0
      );
    }
    expectRelative(
      evaluateQuadratic(varying.stiffness, curvatureDegrees),
      (material.youngsModulus * width * thickness ** 3 * length * (15 / 4)) / 12,
      1e-12
    );
    expectRelative(
      evaluateQuadratic(varying.mass, translationDegrees),
      material.density * width * thickness * length * 1.5,
      1e-12
    );
  });

  test.each([
    'free-free',
    'clamped-free',
    'clamped-clamped',
    'pinned-pinned'
  ] as const)('matches analytic %s frequencies and continuous mass normalization', boundary => {
    const reference = computeBarFrequencies({...BAR, boundary});
    const model = createBeamModalModel({
      ...BEAM,
      boundary,
      elementCount: 40,
      vertexPositions: createLineSamples(BAR.length, 2401)
    });
    for (let mode = 0; mode < BAR.modeCount; mode++) {
      expectRelative(model.frequencies[mode], reference[mode], 0.001);
      for (let other = 0; other <= mode; other++) {
        const dot = integrateLineModeProduct(
          model,
          mode,
          other,
          BAR.length,
          BAR.material.density * BAR.width * BAR.thickness
        );
        expect(Math.abs(dot - Number(mode === other))).toBeLessThan(1e-5);
      }
    }
    if (boundary === 'free-free') {
      expectRelative(model.frequencies[1] / model.frequencies[0], 2.756, 0.01);
      expectRelative(model.frequencies[2] / model.frequencies[0], 5.404, 0.01);
    } else {
      expect(model.modeShapes[0]).toBe(0);
    }
  });

  test('converges at fourth order and agrees across dense and sparse routes', () => {
    const reference = computeBarFrequencies(BAR);
    const coarse = createBeamModalModel({...BEAM, elementCount: 10});
    const fine = createBeamModalModel({...BEAM, elementCount: 20});
    const errorRatio = Math.abs(
      (coarse.frequencies[2] - reference[2]) / (fine.frequencies[2] - reference[2])
    );
    expect(errorRatio).toBeGreaterThan(13);
    expect(errorRatio).toBeLessThan(19);
    const dense = createBeamModalModel({...BEAM, elementCount: 120});
    const sparse = createBeamModalModel({...BEAM, elementCount: 320});
    for (let mode = 0; mode < BAR.modeCount; mode++) {
      expectRelative(sparse.frequencies[mode], dense.frequencies[mode], 2e-6);
    }
  });

  test('uses the wood damping default, with an independent air damping toggle', () => {
    const options: BeamModalOptions = {
      ...BEAM,
      boundary: 'clamped-free',
      elementCount: 30,
      includeRadiationDamping: false
    };
    const dry = createBeamModalModel(options);
    const radiating = createBeamModalModel({...options, includeRadiationDamping: true});
    const analyticBar = createBarModalModel({
      ...BAR,
      boundary: 'clamped-free',
      includeRadiationDamping: false
    });
    for (let mode = 0; mode < BAR.modeCount; mode++) {
      expectRelative(
        dry.dampingRatios[mode],
        (BAR.material.lossFactor * Math.sqrt(dry.frequencies[mode] / 1000)) / 2,
        1e-12
      );
      expectRelative(
        analyticBar.dampingRatios[mode],
        (BAR.material.lossFactor * Math.sqrt(analyticBar.frequencies[mode] / 1000)) / 2,
        1e-12
      );
    }
    expect(radiating.dampingRatios[0]).toBeGreaterThan(dry.dampingRatios[0]);
    const metal = createBeamModalModel({...options, material: MATERIALS.aluminium});
    expect(metal.dampingRatios).toEqual(
      Float64Array.of(...Array(3).fill(MATERIALS.aluminium.lossFactor / 2))
    );
  });

  test('adds the loss laws and matches compact-source radiation power', () => {
    const frequencies = Float64Array.of(50, 100, 100, 100);
    const damping = computeDampingRatios(frequencies, {
      kind: 'combined',
      models: [
        {kind: 'loss-factor', lossFactor: 0.01},
        {
          kind: 'frequency-dependent-loss-factor',
          referenceFrequency: 100,
          lossFactorAtReference: 0.02,
          exponent: 0.5
        }
      ]
    });
    expectRelative(damping[0], 0.005 + 0.01 * Math.sqrt(0.5), 1e-12);
    expectRelative(damping[1], 0.015, 1e-12);
    const moments = computeModalMultipoleMoments({
      modeCount: 4,
      modeShapes: Float64Array.of(1, 1, 1e-5, 1000, 1, 1, -1e-5, 1000),
      samplePositions: Float64Array.of(4.99, 0, 0, 5.01, 0, 0),
      sampleAreas: Float64Array.of(0.005, 0.005)
    });
    const density = 1.2;
    const soundSpeed = 340;
    const dampingRatios = computeRadiationDampingRatios(
      {...moments, frequencies},
      {airDensity: density, speedOfSound: soundSpeed}
    );
    const angularFrequency = 2 * Math.PI * 100;
    const waveNumber = angularFrequency / soundSpeed;
    const energy = angularFrequency ** 2 / 2;
    const monopolePower =
      (density * soundSpeed * waveNumber ** 2 * angularFrequency ** 2 * 0.01 ** 2) / (8 * Math.PI);
    const dipolePower =
      (density * soundSpeed * waveNumber ** 4 * angularFrequency ** 2 * 1e-9 ** 2) / (24 * Math.PI);
    expectRelative(dampingRatios[1], monopolePower / (2 * energy * angularFrequency), 1e-12);
    expectRelative(dampingRatios[1], 2 * dampingRatios[0], 1e-12);
    expect(moments.volumeDisplacements[2]).toBe(0);
    expectRelative(dampingRatios[2], dipolePower / (2 * energy * angularFrequency), 1e-12);
    expect(dampingRatios[2]).toBeLessThan(1e-16);
    expect(dampingRatios[3]).toBe(0.05);
  });
});
