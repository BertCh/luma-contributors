// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {computeBesselJ} from '../../src/modal-analysis/special-functions';
import {WaveEquationSimulator} from '../../src/wave-simulation/wave-equation-cpu';
import type {WaveGridDescriptor} from '../../src/wave-simulation/wave-simulation-types';
import {
  computeSurfaceNormalVelocities,
  sampleSourceVelocity,
  WaveSourceInjector
} from '../../src/wave-simulation/wave-source-injection';

test('projects two modal velocities in the shape basis, with or without explicit modal masses', () => {
  const model: ModalModel = {
    frequencies: new Float64Array([20, 50]),
    dampingRatios: new Float64Array(2),
    modeCount: 2,
    vertexCount: 2,
    vertexPositions: new Float32Array(6),
    modeShapes: new Float32Array([2, -1, 0.5, 3]),
    radiationWeights: new Float64Array(2)
  };
  const target = new Float32Array(2);
  computeSurfaceNormalVelocities(
    model,
    new Float64Array([0.5, -0.25]),
    new Uint32Array([1, 0]),
    target
  );
  expect(Array.from(target)).toEqual([-0.5, 1.25]);
  computeSurfaceNormalVelocities(
    {...model, modalMasses: new Float64Array([4, 9])},
    new Float32Array([0.5, -0.25]),
    [1, 0],
    target
  );
  expect(Array.from(target)).toEqual([-0.5, 1.25]);
});

test.each([
  false,
  true
])('conserves the discrete volume change with local damping, masked=%s', masked => {
  const grid: WaveGridDescriptor = {
    dimensions: 2,
    cellCountX: 5,
    cellCountY: 5,
    cellSize: 0.1,
    waveSpeed: 340,
    timeStep: 0.0001
  };
  const damping = 50;
  const absorbingLayerCells = 2;
  const mask = masked ? new Uint32Array(25).fill(1) : undefined;
  if (mask) mask[6] = 0;
  const simulator = new WaveEquationSimulator({
    grid,
    mask,
    simulation: {stiffness: 0, damping, boundary: 'absorbing'},
    absorbingLayerCells
  });
  const density = 1.3;
  const sliceThickness = 0.4;
  const radiatingArea = 0.005;
  const injector = new WaveSourceInjector({
    grid,
    origin: [0.2, 0.3],
    axes: [2, 0],
    density,
    sliceThickness,
    sources: [{position: [0.425, 9, 0.275], radiatingArea}]
  });
  const velocity = 0.25;
  injector.setSourceVelocities(new Float64Array([velocity]));
  simulator.step(1);
  injector.inject(simulator);
  const field = new Float32Array(25);
  simulator.getField(field);
  const increment =
    (density * grid.waveSpeed ** 2 * grid.timeStep * velocity * radiatingArea) /
    (sliceThickness * grid.cellSize ** 2);
  let accumulated = 0;
  const weights = new Map([
    [5, 0.1875],
    [6, 0.5625],
    [10, 0.0625],
    [11, 0.1875]
  ]);
  for (const [index, pressure] of field.entries()) {
    const width = index % grid.cellCountX;
    const height = Math.floor(index / grid.cellCountX);
    const distance = Math.min(
      width,
      height,
      grid.cellCountX - 1 - width,
      grid.cellCountY - 1 - height
    );
    const sponge = 0.5 * Math.max(0, 1 - distance / absorbingLayerCells) ** 2;
    const weight = (pressure * (1 + damping * grid.timeStep + sponge)) / increment;
    const bilinearWeight = weights.get(index) ?? 0;
    const expected = masked ? (index === 6 ? 0 : bilinearWeight / (1 - 0.5625)) : bilinearWeight;
    expect(Math.abs(weight - expected)).toBeLessThan(1e-7);
    accumulated += weight;
  }
  expect(Math.abs(accumulated - 1)).toBeLessThan(1e-7);
  injector.inject(simulator);
  const repeated = new Float32Array(25);
  simulator.getField(repeated);
  expect(repeated).toEqual(field);
});

test('linearly samples an audio-rate velocity at grid half-step times', () => {
  const signal = new Float32Array([0, 1, -1, 0]);
  expect(sampleSourceVelocity(signal, 48000, 0.5 / 48000)).toBe(0.5);
  expect(sampleSourceVelocity(signal, 48000, 1.75 / 48000)).toBeCloseTo(-0.5, 14);
  expect(sampleSourceVelocity(signal, 48000, 3.5 / 48000)).toBe(0);
});

function computeHankelMagnitude(argument: number): number {
  // NIST DLMF 10.8.2, convergent Y0 series. The test arguments are at most 6π.
  const besselFirst = computeBesselJ(0, argument);
  let term = 1;
  let harmonicNumber = 0;
  let correction = 0;
  for (let order = 1; order <= 48; order++) {
    term *= -((argument / (2 * order)) ** 2);
    harmonicNumber += 1 / order;
    correction -= term * harmonicNumber;
  }
  const besselSecond =
    (2 / Math.PI) * ((Math.log(argument / 2) + 0.5772156649015329) * besselFirst + correction);
  return Math.hypot(besselFirst, besselSecond);
}

test('radiates harmonic pressure with cylindrical spreading, physical amplitude and linearity', () => {
  const centre = 120;
  const wavelengthInCells = 16;
  const stepsPerPeriod = 24;
  const cellSize = 0.04;
  const waveSpeed = 343;
  const wavelength = wavelengthInCells * cellSize;
  const frequency = waveSpeed / wavelength;
  const grid: WaveGridDescriptor = {
    dimensions: 2,
    cellCountX: 2 * centre + 1,
    cellCountY: 2 * centre + 1,
    cellSize,
    waveSpeed,
    timeStep: 1 / (stepsPerPeriod * frequency)
  };
  const radiatingArea = 0.03;
  const sliceThickness = 0.2;
  const density = 1.2;
  const drive = 0.005;
  const radii = [2 * wavelengthInCells, 3 * wavelengthInCells];
  const measurementStart = 6 * stepsPerPeriod;
  const measurementEnd = 10 * stepsPerPeriod;
  const angularStep = (2 * Math.PI) / stepsPerPeriod;
  function measureAmplitudes(velocityScale: number): number[] {
    const simulator = new WaveEquationSimulator({
      grid,
      simulation: {boundary: 'absorbing', stiffness: 0, damping: 0},
      absorbingLayerCells: 12
    });
    const injector = new WaveSourceInjector({
      grid,
      origin: [-centre * cellSize, -centre * cellSize],
      sliceThickness,
      sources: [{position: [0, 0, 0], radiatingArea}]
    });
    const velocity = new Float64Array(1);
    const inPhase = new Float64Array(radii.length);
    const quadrature = new Float64Array(radii.length);
    // Ramp for two periods. The first return from the sponge to the farther microphone
    // takes >250 steps at this Courant number, beyond the four measured periods.
    for (let step = 0; step < measurementEnd; step++) {
      const ramp = Math.min(1, (step + 0.5) / (2 * stepsPerPeriod));
      velocity[0] =
        drive *
        velocityScale *
        (0.5 - 0.5 * Math.cos(Math.PI * ramp)) *
        Math.sin(angularStep * (step + 0.5));
      injector.setSourceVelocities(velocity);
      simulator.step(1);
      injector.inject(simulator);
      if (step >= measurementStart) {
        for (const [index, radius] of radii.entries()) {
          const pressure = simulator.sample(centre + radius, centre);
          inPhase[index] += pressure * Math.cos(angularStep * (step + 1));
          quadrature[index] += pressure * Math.sin(angularStep * (step + 1));
        }
      }
    }
    return radii.map(
      (_, index) =>
        (2 * Math.hypot(inPhase[index], quadrature[index])) / (measurementEnd - measurementStart)
    );
  }

  const amplitudes = measureAmplitudes(1);
  const doubled = measureAmplitudes(2);
  const geometricRatio = Math.sqrt(radii[0] / radii[1]);
  console.log({
    cylindricalSpreadingError: Math.abs(amplitudes[1] / (amplitudes[0] * geometricRatio) - 1)
  });
  // The far-field approximation has a finite-radius error; 0.25% also excludes 1/r spreading.
  expect(Math.abs(amplitudes[1] / (amplitudes[0] * geometricRatio) - 1)).toBeLessThan(0.0025);
  const angularFrequency = 2 * Math.PI * frequency;
  const lineVolumeVelocity = (drive * radiatingArea) / sliceThickness;
  for (const [index, radius] of radii.entries()) {
    // The continuum Hankel amplitude has a ~0.84% mismatch on this 16-cells/λ grid.
    // Retain the 10% continuum budget for the finite grid and source bandwidth.
    // It excludes using a missing slice-thickness or cell-area factor.
    const argument = (angularFrequency * radius * cellSize) / waveSpeed;
    const expected =
      ((density * angularFrequency * lineVolumeVelocity) / 4) * computeHankelMagnitude(argument);
    console.log({radius, hankelRelativeError: Math.abs(amplitudes[index] / expected - 1)});
    expect(Math.abs(amplitudes[index] / expected - 1)).toBeLessThan(0.1);
    // Linearity regression for the source plumbing.
    expect(doubled[index] / amplitudes[index]).toBeCloseTo(2, 12);
  }
});
