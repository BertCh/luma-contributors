// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeWaveEquationOnCPU,
  getDiscreteWaveModeFrequency,
  getRectangularMembraneModeFrequency,
  getStableTimeStep,
  getWaveEquationParameterValues,
  getWaveModeFrequency1D,
  getWaveStabilityLimit,
  WAVE_COURANT_LIMIT_1D,
  WaveEquationSimulator,
  type WaveFieldState,
  type WaveGridDescriptor,
  type WaveSimulationParameters
} from '@luma-contributors/acoustics/wave-simulation';
import {expect, test} from 'vitest';

const FIXED: WaveSimulationParameters = {boundary: 'fixed', stiffness: 0, damping: 0};

function createGrid(
  spatial: Omit<WaveGridDescriptor, 'timeStep'>,
  simulation = FIXED
): WaveGridDescriptor {
  return {...spatial, timeStep: getStableTimeStep(spatial, simulation)};
}

function createString(
  cellCountX: number,
  length: number,
  waveSpeed: number,
  simulation = FIXED
): WaveGridDescriptor {
  return createGrid(
    {dimensions: 1, cellCountX, cellCountY: 1, cellSize: length / (cellCountX + 1), waveSpeed},
    simulation
  );
}

function createSineMode(grid: WaveGridDescriptor, modeX: number, modeY = 1): WaveFieldState {
  const {cellCountX, cellCountY, dimensions} = grid;
  const current = Float32Array.from({length: cellCountX * cellCountY}, (_, index) => {
    const x = index % cellCountX;
    const y = Math.floor(index / cellCountX);
    return (
      Math.sin((Math.PI * modeX * (x + 1)) / (cellCountX + 1)) *
      (dimensions === 1 ? 1 : Math.sin((Math.PI * modeY * (y + 1)) / (cellCountY + 1)))
    );
  });
  return {current, previous: current.slice()};
}

function sampleWave(
  simulator: WaveEquationSimulator,
  grid: WaveGridDescriptor,
  duration: number,
  x: number,
  y = 0
): Float64Array {
  const samples = new Float64Array(Math.ceil(duration / grid.timeStep) + 1);
  for (let index = 0; index < samples.length; index++) {
    samples[index] = simulator.sample(x, y);
    simulator.step(1);
  }
  expect(samples.every(Number.isFinite)).toBe(true);
  return samples;
}

function estimateCrossingFrequency(samples: Float64Array, timeStep: number): number {
  let firstCrossing = NaN;
  let lastCrossing = NaN;
  let crossingCount = 0;
  for (let index = 1; index < samples.length; index++) {
    const before = samples[index - 1];
    const after = samples[index];
    if (before < 0 && after >= 0) {
      lastCrossing = index - 1 - before / (after - before);
      if (crossingCount === 0) firstCrossing = lastCrossing;
      crossingCount++;
    }
  }
  expect(crossingCount).toBeGreaterThan(1);
  return (crossingCount - 1) / ((lastCrossing - firstCrossing) * timeStep);
}

function expectRelativeError(actual: number, expected: number, tolerance: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual / expected - 1)).toBeLessThan(tolerance);
}

function computeSpectrumPower(samples: Float64Array, radiansPerSample: number): number {
  let real = 0;
  let imaginary = 0;
  for (let index = 0; index < samples.length; index++) {
    const window = 0.5 * (1 - Math.cos((2 * Math.PI * index) / (samples.length - 1)));
    const phase = radiansPerSample * index;
    real += window * samples[index] * Math.cos(phase);
    imaginary += window * samples[index] * Math.sin(phase);
  }
  return real ** 2 + imaginary ** 2;
}

function estimateLowestPeak(samples: Float64Array, timeStep: number): number {
  const frequencySpacing = 1 / (4 * samples.length * timeStep);
  const powers = Array.from({length: 321}, (_, bin) =>
    computeSpectrumPower(samples, 2 * Math.PI * bin * frequencySpacing * timeStep)
  );
  const threshold = Math.max(...powers) * 0.01;
  for (let bin = 1; bin < powers.length - 1; bin++) {
    const [left, center, right] = [powers[bin - 1], powers[bin], powers[bin + 1]];
    if (center > threshold && center > left && center >= right) {
      return (bin + (0.5 * (left - right)) / (left - 2 * center + right)) * frequencySpacing;
    }
  }
  return NaN;
}

test('a plucked 0.65 m string rings at its tensile fundamental', () => {
  const length = 0.65;
  const waveSpeed = Math.sqrt(60 / 0.006);
  const grid = createString(259, length, waveSpeed);
  const current = Float32Array.from({length: 259}, (_, index) => {
    const position = (index + 1) / 260;
    return Math.min(position / 0.35, (1 - position) / 0.65);
  });
  const simulator = new WaveEquationSimulator({
    grid,
    simulation: FIXED,
    initialState: {current, previous: current}
  });
  const frequency = estimateCrossingFrequency(
    sampleWave(simulator, grid, 0.55, 129),
    grid.timeStep
  );
  const continuum = waveSpeed / (2 * length);
  const discrete = getDiscreteWaveModeFrequency(grid, FIXED, [1]);
  // The analytic grid oracle uses the Dirichlet sine eigenvalue. Allow the ~6e-6
  // crossing-estimator bias of the broadband pluck, while excluding a one-cell length error (~0.4%).
  expectRelativeError(frequency, continuum, 8e-5);
  expectRelativeError(frequency, discrete, 7e-5);
  // Closed-form helper regression check, separate from the time-domain measurement.
  expectRelativeError(getWaveModeFrequency1D(length, waveSpeed, 1), continuum, 1e-12);
  console.log({
    stringFrequency: frequency,
    continuum,
    discrete,
    relativeError: Math.abs(frequency / discrete - 1)
  });
});

test('square membrane modes and a raised-cosine strike recover the tensile resonances', () => {
  const side = 0.3;
  const waveSpeed = Math.sqrt(1250 / 0.5);
  const grid = createGrid({
    dimensions: 2,
    cellCountX: 59,
    cellCountY: 59,
    cellSize: side / 60,
    waveSpeed
  });
  for (const modeX of [1, 2]) {
    const simulator = new WaveEquationSimulator({
      grid,
      simulation: FIXED,
      initialState: createSineMode(grid, modeX)
    });
    const samples = sampleWave(simulator, grid, 0.12, 14, 29);
    const frequency = estimateCrossingFrequency(samples, grid.timeStep);
    const continuum = (waveSpeed * Math.sqrt(modeX ** 2 + 1)) / (2 * side);
    const discrete = getDiscreteWaveModeFrequency(grid, FIXED, [modeX, 1]);
    // The (2, 1) mode differs from the continuum by ~1.6e-4 due to grid dispersion.
    expectRelativeError(frequency, continuum, 2e-4);
    // The analytic lattice frequency resolves the dispersion itself, including the y-axis term.
    expectRelativeError(frequency, discrete, 2e-7);
    // Closed-form helper regression check.
    expectRelativeError(
      getRectangularMembraneModeFrequency(side, side, waveSpeed, modeX, 1),
      continuum,
      1e-12
    );
    console.log({
      membraneModeX: modeX,
      frequency,
      continuum,
      discrete,
      relativeError: Math.abs(frequency / discrete - 1)
    });
  }
  const simulator = new WaveEquationSimulator({grid, simulation: FIXED});
  simulator.strike({sourceX: 23.25, sourceY: 27, sourceRadius: 4, sourceAmplitude: 1});
  const samples = sampleWave(simulator, grid, 0.2, 29, 29);
  const peak = estimateLowestPeak(samples, grid.timeStep);
  // Allow windowed peak-estimator bias (~1e-4), while excluding an endpoint off by one cell (~1.7%).
  expectRelativeError(peak, (waveSpeed * Math.SQRT2) / (2 * side), 0.001);
  console.log({membraneStrikeFrequency: peak});
});

test('stiff-string partials follow the continuous and discrete dispersion laws', () => {
  const length = 0.65;
  const waveSpeed = 100;
  const simulation = {...FIXED, stiffness: 2};
  // 259 unknowns at 2.5 mm spacing. Independent sine initial conditions isolate each partial.
  const grid = createString(259, length, waveSpeed, simulation);
  const stiffnessRatio = (simulation.stiffness * Math.PI ** 2) / (waveSpeed ** 2 * length ** 2);
  for (const mode of [1, 2, 3, 4]) {
    const simulator = new WaveEquationSimulator({
      grid,
      simulation,
      initialState: createSineMode(grid, mode)
    });
    const frequency = estimateCrossingFrequency(
      sampleWave(simulator, grid, 0.12, 36),
      grid.timeStep
    );
    const continuum =
      ((mode * waveSpeed) / (2 * length)) * Math.sqrt(1 + stiffnessRatio * mode ** 2);
    const discrete = getDiscreteWaveModeFrequency(grid, simulation, [mode]);
    // Allow continuum grid dispersion (~1e-4 for mode 4). At lattice precision even
    // the continuum frequency of mode 1 (~6e-6 away) fails the discrete assertion.
    expectRelativeError(frequency, continuum, 2e-4);
    expectRelativeError(frequency, discrete, 1.5e-8);
    // Closed-form helper regression check.
    expectRelativeError(
      getWaveModeFrequency1D(length, waveSpeed, mode, simulation.stiffness),
      continuum,
      1e-12
    );
    console.log({
      stiffStringMode: mode,
      frequency,
      continuum,
      discrete,
      relativeError: Math.abs(frequency / discrete - 1)
    });
  }
});

test('the amplitude of a damped mode follows the exponential envelope', () => {
  const simulation = {...FIXED, damping: 9};
  const grid = createString(59, 0.65, 100, simulation);
  const simulator = new WaveEquationSimulator({
    grid,
    simulation,
    initialState: createSineMode(grid, 1)
  });
  const samples = sampleWave(simulator, grid, 0.35, 29);
  const peaks: {sampleIndex: number; amplitude: number}[] = [];
  for (let index = 1; index < samples.length - 1; index++) {
    const amplitude = samples[index];
    if (amplitude > 0 && amplitude > samples[index - 1] && amplitude >= samples[index + 1]) {
      peaks.push({sampleIndex: index, amplitude});
    }
  }
  expect(peaks.length).toBeGreaterThan(20);
  const first = peaks[0];
  const last = peaks[peaks.length - 1];
  const elapsed = (last.sampleIndex - first.sampleIndex) * grid.timeStep;
  const actual = last.amplitude / first.amplitude;
  const expected = Math.exp(-simulation.damping * elapsed);
  // Allow ~8e-6 peak sampling and time-discretization bias. A one-sided damping
  // difference shifts the rate by order damping * timeStep and exceeds this bound.
  expectRelativeError(actual, expected, 9e-5);
  console.log({
    dampedEnvelopeRatio: actual,
    expected,
    relativeError: Math.abs(actual / expected - 1)
  });
});

function computeDiscreteEnergy(
  current: Float32Array,
  previous: Float32Array,
  grid: WaveGridDescriptor,
  fixed: boolean
): number {
  const {cellCountX, cellCountY} = grid;
  let kinetic = 0;
  let potential = 0;
  for (let y = 0; y < cellCountY; y++) {
    for (let x = 0; x < cellCountX; x++) {
      const index = y * cellCountX + x;
      kinetic += ((current[index] - previous[index]) / grid.timeStep) ** 2;
      if (x + 1 < cellCountX) {
        potential +=
          (current[index + 1] - current[index]) * (previous[index + 1] - previous[index]);
      }
      if (y + 1 < cellCountY) {
        potential +=
          (current[index + cellCountX] - current[index]) *
          (previous[index + cellCountX] - previous[index]);
      }
      if (fixed) {
        const edgeCount =
          Number(x === 0) +
          Number(x === cellCountX - 1) +
          (grid.dimensions === 2 ? Number(y === 0) + Number(y === cellCountY - 1) : 0);
        potential += edgeCount * current[index] * previous[index];
      }
    }
  }
  // Leapfrog's invariant pairs the spatial gradient at adjacent times.
  return 0.5 * (kinetic + (grid.waveSpeed / grid.cellSize) ** 2 * potential);
}

test.each([
  'fixed',
  'free'
] as const)('the undamped %s grid preserves discrete energy', boundary => {
  const grid = createGrid({
    dimensions: 2,
    cellCountX: 15,
    cellCountY: 13,
    cellSize: 0.01,
    waveSpeed: 20
  });
  const initialState = createSineMode(grid, 4, 3);
  const simulator = new WaveEquationSimulator({
    grid,
    simulation: {...FIXED, boundary},
    initialState
  });
  const {current, previous} = initialState;
  const initialEnergy = computeDiscreteEnergy(current, previous, grid, boundary === 'fixed');
  let maximumRelativeError = 0;
  for (let step = 1; step <= 10_000; step++) {
    simulator.step(1);
    simulator.getField(current);
    if (step % 10 === 0) {
      const energy = computeDiscreteEnergy(current, previous, grid, boundary === 'fixed');
      expect(Number.isFinite(energy)).toBe(true);
      maximumRelativeError = Math.max(maximumRelativeError, Math.abs(energy / initialEnergy - 1));
    }
    previous.set(current);
  }
  // Allow float32 readback error in the leapfrog invariant. Using the same-time
  // potential energy instead would produce oscillations well above this bound.
  expect(maximumRelativeError).toBeLessThan(boundary === 'fixed' ? 7e-7 : 5e-7);
  console.log({boundary, maximumRelativeError});
});

test('an absorbing sponge dissipates more than 95% of a pulse on a 2D grid', () => {
  const simulation = {...FIXED, boundary: 'absorbing' as const};
  const grid = createGrid({
    dimensions: 2,
    cellCountX: 101,
    cellCountY: 101,
    cellSize: 0.01,
    waveSpeed: 30
  });
  const current = Float32Array.from({length: 101 ** 2}, (_, index) => {
    const x = (index % 101) - 50;
    const y = Math.floor(index / 101) - 50;
    return Math.exp(-(x ** 2 + y ** 2) / 36);
  });
  const initialState = {current, previous: current};
  const initialEnergy = computeDiscreteEnergy(current, current, grid, false);
  // Run for several crossings so reflected energy also encounters the layer.
  const result = computeWaveEquationOnCPU(initialState, {grid, simulation, stepCount: 480});
  const remainingFraction =
    computeDiscreteEnergy(result.current, result.previous, grid, false) / initialEnergy;
  expect(Number.isFinite(remainingFraction)).toBe(true);
  expect(remainingFraction).toBeLessThan(0.05);
  console.log({spongeEnergyRemoved: 1 - remainingFraction});
});

test('a fixed mask obstacle splits a string at the zero-valued ghost cell', () => {
  const grid = createString(129, 0.65, 100);
  const current = new Float32Array(129);
  const mask = new Uint32Array(129).fill(1);
  mask[64] = 0;
  for (let index = 0; index < 64; index++) current[index] = Math.sin((Math.PI * (index + 1)) / 65);
  current[64] = 42;
  const simulator = new WaveEquationSimulator({
    grid,
    simulation: FIXED,
    mask,
    initialState: {current, previous: current}
  });
  const frequency = estimateCrossingFrequency(sampleWave(simulator, grid, 0.25, 31), grid.timeStep);
  // The half-string continuum frequency differs by ~2e-5 from grid dispersion.
  // Counting the solid as an additional live cell shifts it by ~1.5%.
  expectRelativeError(frequency, grid.waveSpeed / (2 * 65 * grid.cellSize), 1e-4);
  const field = new Float32Array(129);
  simulator.getField(field);
  expect(field.subarray(64).every(value => value === 0)).toBe(true);
  console.log({maskedStringFrequency: frequency});
});

test('applies one raised-cosine displacement to the current level before stepping', () => {
  const grid: WaveGridDescriptor = {
    dimensions: 1,
    cellCountX: 3,
    cellCountY: 1,
    cellSize: 1,
    waveSpeed: 1,
    timeStep: 0.5
  };
  const state = {current: new Float32Array(3), previous: new Float32Array(3)};
  const parameters = getWaveEquationParameterValues(
    {damping: 0, sourceX: 1, sourceY: 99, sourceRadius: 2, sourceAmplitude: 2},
    new Float32Array(9).fill(42)
  );
  expect([...parameters]).toEqual([0, 1, 99, 2, 2, 0, 0, 0, 42]);
  const output = computeWaveEquationOnCPU(state, {
    grid,
    simulation: FIXED,
    stepCount: 2,
    parameters
  });
  // Strike [1, 2, 1]; the next two levels are [2, 3.5, 2] and [2.875, 4.25, 2.875].
  expect([...output.previous]).toEqual([2, 3.5, 2]);
  expect([...output.current]).toEqual([2.875, 4.25, 2.875]);
  expect([...state.current, ...state.previous]).toEqual([0, 0, 0, 0, 0, 0]);
  const simulator = new WaveEquationSimulator({grid, simulation: FIXED, initialState: output});
  simulator.reset();
  expect(simulator.sample(1, 0)).toBe(0);
});

test('scales the two stiff membrane forces separately at free edges and obstacles', () => {
  const grid: WaveGridDescriptor = {
    dimensions: 2,
    cellCountX: 2,
    cellCountY: 2,
    cellSize: 0.5,
    waveSpeed: 1,
    timeStep: 1 / 8
  };
  const initial = Float32Array.of(1, 0, 0, 99);
  const simulator = new WaveEquationSimulator({
    grid,
    simulation: {boundary: 'free', stiffness: 1 / 16, damping: 0},
    mask: Uint32Array.of(1, 1, 1, 0),
    initialState: {current: initial, previous: initial}
  });
  simulator.step(1);
  const field = new Float32Array(4);
  simulator.getField(field);
  // The first and second unscaled stencils are [-2, 1, 1, 0] and [6, -3, -3, 0].
  // Their coefficients in the recurrence are 1/16 and -1/64 respectively.
  expect(field).toEqual(Float32Array.of(50 / 64, 7 / 64, 7 / 64, 0));
});

test('validates the stiff time-step limit and the even submission step count', () => {
  const grid = createString(23, 1, 10);
  const simulation = {...FIXED, stiffness: 1};
  const limit = getWaveStabilityLimit(grid, simulation);
  const eigenvalue = 4 / grid.cellSize ** 2;
  const expected = 2 * Math.sqrt((1 - 1e-9) / (100 * eigenvalue + eigenvalue ** 2));
  // 1e-12 relative error in stability helper arithmetic.
  expectRelativeError(limit.maximumTimeStep, expected, 1e-12);
  expectRelativeError(limit.courantNumber, (grid.waveSpeed * grid.timeStep) / grid.cellSize, 1e-12);
  expect(WAVE_COURANT_LIMIT_1D).toBe(1);
  expect(() => new WaveEquationSimulator({grid, simulation})).toThrow(
    /^wave-equation.*timeStep.*limit/
  );
  const state = {current: new Float32Array(23), previous: new Float32Array(23)};
  expect(() => computeWaveEquationOnCPU(state, {grid, simulation: FIXED, stepCount: 3})).toThrow(
    /^wave-equation.*stepCount.*even/
  );
});

test('absorbing edge damping uses a rigid obstacle and overrides the default damping', () => {
  const grid: WaveGridDescriptor = {
    dimensions: 1,
    cellCountX: 3,
    cellCountY: 1,
    cellSize: 1,
    waveSpeed: 1,
    timeStep: 0.5
  };
  const state = {
    current: new Float32Array([0, 99, 0]),
    previous: new Float32Array([1, 99, 1])
  };
  const result = computeWaveEquationOnCPU(state, {
    grid,
    simulation: {boundary: 'absorbing', stiffness: 0.1, damping: 8},
    stepCount: 2,
    parameters: getWaveEquationParameterValues({damping: 0}),
    mask: new Uint32Array([1, 0, 1])
  });
  // Each live cell has two rigid ghosts, so both Laplacians vanish. The sponge gives σΔt = 1/2:
  // (0, 1) advances to (-1/3, 0), then (-4/9, -1/3), within 1e-7 relative after float32 rounding.
  for (const index of [0, 2]) {
    expectRelativeError(result.current[index], -4 / 9, 1e-7);
    expectRelativeError(result.previous[index], -1 / 3, 1e-7);
  }
  expect(result.current[1]).toBe(0);
  expect(result.previous[1]).toBe(0);
});

test('measures the steady-state CPU render rate on a 256 by 256 grid', () => {
  const grid = createGrid({
    dimensions: 2,
    cellCountX: 256,
    cellCountY: 256,
    cellSize: 0.01,
    waveSpeed: 50
  });
  const simulator = new WaveEquationSimulator({grid, simulation: FIXED});
  simulator.strike({sourceX: 128, sourceY: 128, sourceRadius: 8, sourceAmplitude: 1});
  simulator.step(200);
  const start = performance.now();
  simulator.step(800);
  const cellUpdatesPerSecond = (800 * 256 ** 2 * 1000) / (performance.now() - start);
  expect(Number.isFinite(cellUpdatesPerSecond)).toBe(true);
  expect(Number.isFinite(simulator.sample(130, 132))).toBe(true);
  console.log({cellUpdatesPerSecond});
});
