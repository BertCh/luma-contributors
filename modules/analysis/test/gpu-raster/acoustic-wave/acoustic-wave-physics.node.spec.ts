// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createGPURickerWavelet} from '../../../src/raster-analysis/acoustic-wave/acoustic-wave-parameters';
import {advanceAcousticWaveReference} from './acoustic-wave-oracle';

const TIME_STEP = 0.5;

it('retains a representable pressure decrement when the sponge drag is below one float32 ulp', () => {
  const rigidWall = new Uint32Array(64).fill(1);
  rigidWall[0] = 0;
  const pressure = new Float32Array(64);
  pressure[0] = 1;
  const halfDrag = 147 / 2 ** 33;
  const expected = Math.fround((1 - halfDrag) / (1 + halfDrag));
  expect(expected).toBe(1 - 2 ** -24);
  const result = advanceAcousticWaveReference({
    width: 8,
    height: 8,
    timeStep: 2 ** -25,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array(64).fill(1),
    rigidWall,
    pressure,
    spongeWidth: 4,
    stepCount: 1
  });
  expect(result.pressure[0]).toBe(expected);
});

it('matches the hand-computed one-row pulse and its staggered face velocities', () => {
  const result = advanceAcousticWaveReference({
    width: 3,
    height: 1,
    timeStep: TIME_STEP,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array([1, 1, 1]),
    pressure: new Float32Array([0, 1, 0]),
    receivers: [1, 0],
    stepCount: 1
  });
  expect([...result.pressure]).toEqual([0.25, 0.5, 0.25]);
  expect([...result.particleVelocity]).toEqual([-0.5, 0, 0.5, 0, 0, 0]);
  expect([...result.peakPressure]).toEqual([0.25, 1, 0.25]);
  expect([...result.samples]).toEqual([0.5, 0.25]);
});

it.each([
  {rowSpacing: 1, east: 2 ** 26, west: 1, north: 2 ** 26},
  {rowSpacing: 1, east: 2 ** 80, west: 1, north: 2 ** 80},
  {rowSpacing: 1.5, east: 2 ** 25, west: 0, north: 3 * 2 ** 24}
])('retains the exact receiver sample with face velocities $east, $west, 0, $north', faces => {
  const particleVelocity = new Float32Array(18);
  particleVelocity[8] = faces.east; // Cell 4's positive column face.
  particleVelocity[6] = faces.west; // Cell 3's positive column face.
  particleVelocity[3] = faces.north; // Cell 1's positive row face.
  const result = advanceAcousticWaveReference({
    width: 3,
    height: 3,
    rowSpacing: faces.rowSpacing,
    timeStep: TIME_STEP,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array(9).fill(1),
    particleVelocity,
    receivers: [4],
    stepCount: 1
  });
  expect(result.samples[0]).toBe(0.5);
});

it('propagates the one-dimensional d’Alembert split from time-centered initial conditions', () => {
  const width = 201;
  const stepCount = 40;
  const pulse = (column: number) => Math.exp(-(((column - 100) / 8) ** 2) / 2);
  const pressure = Float32Array.from({length: width}, (_, column) => pulse(column));
  const particleVelocity = Float32Array.from({length: 2 * width}, (_, component) => {
    const face = Math.floor(component / 2) + 0.5;
    return component % 2 ? 0 : (pulse(face + TIME_STEP / 2) - pulse(face - TIME_STEP / 2)) / 2;
  });
  const result = advanceAcousticWaveReference({
    width,
    height: 1,
    timeStep: TIME_STEP,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array(width).fill(1),
    pressure,
    particleVelocity,
    stepCount
  });
  const distance = TIME_STEP * stepCount;
  let maximumError = 0;
  for (const [column, actual] of result.pressure.entries()) {
    const exact = (pulse(column - distance) + pulse(column + distance)) / 2;
    maximumError = Math.max(maximumError, Math.abs(actual - exact));
  }
  expect(maximumError).toBeLessThan(0.002);
  expect(result.pressure[80]).toBeGreaterThan(0.49);
  expect(result.pressure[120]).toBeGreaterThan(0.49);
});

it('propagates a 2D Ricker point-source pulse at distance divided by sound speed', () => {
  const width = 149;
  const height = 149;
  const source = 74 * width + 59;
  const receivers = [source + 16, source + 38, source + 24 * width + 24];
  const distances = [16, 38, Math.hypot(24, 24)];
  const peakTime = 36;
  const stepCount = 168;
  const wavelet = createGPURickerWavelet({
    timeStep: TIME_STEP,
    sampleCount: stepCount,
    peakFrequency: 0.03,
    peakTime
  });
  const result = advanceAcousticWaveReference({
    width,
    height,
    timeStep: TIME_STEP,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array(width * height).fill(1),
    sources: {cells: [source], samples: wavelet},
    receivers,
    spongeWidth: 13,
    stepCount
  });
  const arrivals = distances.map((distance, receiverIndex) => {
    let bestStep = 0;
    let amplitude = -Infinity;
    for (let step = 0; step < stepCount; step++) {
      const sample = result.samples[step * receivers.length + receiverIndex];
      expect(Number.isFinite(sample)).toBe(true);
      if (sample > amplitude) {
        bestStep = step;
        amplitude = sample;
      }
    }
    expect(amplitude).toBeGreaterThan(0.005);
    const arrival = (bestStep + 1) * TIME_STEP;
    // A 2D pressure trace has a Green-function tail; use its peak as a band-limited pick.
    expect(Math.abs(arrival - peakTime - distance)).toBeLessThanOrEqual(6);
    return arrival;
  });
  expect(Math.abs(arrivals[1] - arrivals[0] - (distances[1] - distances[0]))).toBeLessThanOrEqual(
    2
  );
  expect(Math.abs(arrivals[2] - arrivals[0] - (distances[2] - distances[0]))).toBeLessThanOrEqual(
    2
  );
});

it('reflects pressure with positive sign like an image source at a rigid face', () => {
  const width = 65;
  const height = 33;
  const stepCount = 23;
  const wallColumn = 26;
  const sourceColumn = 30;
  const sourceRow = 16;
  const source = sourceRow * width + sourceColumn;
  const image = sourceRow * width + (2 * wallColumn + 1 - sourceColumn);
  const common = {
    width,
    height,
    timeStep: TIME_STEP,
    maximumSoundSpeed: 1,
    soundSpeed: new Float32Array(width * height).fill(1),
    receivers: [source],
    stepCount
  };
  const rigidWall = Uint32Array.from({length: width * height}, (_, cell) =>
    Number(cell % width === wallColumn)
  );
  const reflected = advanceAcousticWaveReference({
    ...common,
    rigidWall,
    sources: {cells: [source], samples: new Float32Array([1])}
  });
  const symmetric = advanceAcousticWaveReference({
    ...common,
    sources: {cells: [source, image], samples: new Float32Array([1, 1])}
  });
  const unreflected = advanceAcousticWaveReference({
    ...common,
    sources: {cells: [source], samples: new Float32Array([1])}
  });
  let maximumReflection = 0;
  for (const [step, sample] of reflected.samples.entries()) {
    expect(Math.abs(sample - symmetric.samples[step])).toBeLessThan(2e-6);
    maximumReflection = Math.max(maximumReflection, Math.abs(sample - unreflected.samples[step]));
  }
  expect(maximumReflection).toBeGreaterThan(0.01);
  for (const [cell, value] of reflected.pressure.entries()) {
    if (cell % width > wallColumn)
      expect(Math.abs(value - symmetric.pressure[cell])).toBeLessThan(2e-6);
    else expect(value).toBe(0);
  }
});

it('conserves source-free staggered energy without drag and dissipates it with the sponge', () => {
  const width = 41;
  const height = 29;
  const stepCount = 64;
  const packet = (column: number, row: number) =>
    Math.exp(-((column - 9) ** 2 + (row - 14) ** 2) / 21);
  const pressure = Float32Array.from({length: width * height}, (_, cell) =>
    packet(cell % width, Math.floor(cell / width))
  );
  const particleVelocity = Float32Array.from({length: 2 * width * height}, (_, face) => {
    const cell = Math.floor(face / 2);
    return face % 2 || cell % width === width - 1
      ? 0
      : -packet((cell % width) + 0.5 - TIME_STEP / 2, Math.floor(cell / width));
  });
  // For normalized velocity u and equal speed, the leapfrog invariant is
  // ||p||² + ||u||² - <u, B p>, where B is the Courant-weighted forward face gradient.
  const energy = (cellPressure: Float32Array, faces: Float32Array) => {
    let sum = 0;
    for (let cell = 0; cell < cellPressure.length; cell++) {
      const value = cellPressure[cell];
      sum += value * value;
      if (cell % width !== width - 1) {
        const velocity = faces[2 * cell];
        sum += velocity * (velocity - TIME_STEP * (cellPressure[cell + 1] - value));
      }
      if (cell + width < cellPressure.length) {
        const velocity = faces[2 * cell + 1];
        sum += velocity * (velocity - TIME_STEP * (cellPressure[cell + width] - value));
      }
    }
    return sum;
  };
  const initialEnergy = energy(pressure, particleVelocity);
  const tolerance = 4e-6 * initialEnergy;
  const measure = (spongeWidth: number) => {
    const energies = [initialEnergy];
    advanceAcousticWaveReference({
      width,
      height,
      timeStep: TIME_STEP,
      maximumSoundSpeed: 1,
      soundSpeed: new Float32Array(width * height).fill(1),
      pressure,
      particleVelocity,
      stepCount,
      spongeWidth,
      onStep: (nextPressure, nextVelocity) => energies.push(energy(nextPressure, nextVelocity))
    });
    return energies;
  };
  for (const value of measure(0)) {
    expect(Math.abs(value - initialEnergy)).toBeLessThan(tolerance);
  }
  const damped = measure(9);
  for (let step = 1; step < damped.length; step++) {
    expect(damped[step]).toBeGreaterThan(0);
    expect(damped[step] - damped[step - 1]).toBeLessThan(tolerance);
  }
  expect(damped[stepCount]).toBeLessThan(0.5 * initialEnergy);
});
