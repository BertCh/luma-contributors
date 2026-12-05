// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  buildNearshoreWavesInitialState,
  computeNearshoreWavesOnCPU,
  getGPUNearshoreWavesParameterValues,
  GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH,
  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH
} from '../../../src/raster-analysis/nearshore-waves/index';
import {
  CPUWaveModel,
  resolveNearshoreComponents
} from '../../../src/raster-analysis/nearshore-waves/cpu-wave-model';
import {
  MadsenSorensenStep,
  WAVE_STATE_STRIDE
} from '../../../src/raster-analysis/nearshore-waves/ms-wave-step';
import {resolveNearshoreWavesOptions} from '../../../src/raster-analysis/nearshore-waves/nearshore-waves-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getWaveNumber,
  WAVE_GRAVITY
} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';

it('preserves the base parameter block and appends explicit Manning roughness', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  const ordinary = getGPUNearshoreWavesParameterValues({reset: true}, grid);
  const extended = getGPUNearshoreWavesParameterValues({reset: true, manning: 0.034}, grid);
  expect(ordinary).toHaveLength(GPU_NEARSHORE_WAVES_PARAMETER_LENGTH);
  expect(extended).toHaveLength(GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH);
  expect(extended.slice(0, ordinary.length)).toEqual(ordinary);
  expect(extended[11]).toBe(Math.fround(0.034));
  expect(() => getGPUNearshoreWavesParameterValues({manning: -0.01}, grid)).toThrow(/manning/);
});

it('samples the maker Airy field at the cell and face centres and closes dry faces', () => {
  const width = 4;
  const grid = makeGPURasterMetadata({width, height: 2, cellSize: 3});
  const elevation = Float32Array.of(-4, -4, 1, -4, -4, -4, -4, -4);
  const validity = Uint32Array.of(1, 1, 1, 0, 1, 1, 1, 1);
  const period = 8;
  const amplitude = 0.12;
  const phase = 0.7;
  const waveMakerDepth = 4;
  const components = Float32Array.of(amplitude, period, 315, phase, 1, 2, 0, 0);
  const initial = buildNearshoreWavesInitialState({
    grid,
    elevation,
    validity,
    components,
    componentCount: 1,
    waveMakerDepth
  });
  const frequency = (2 * Math.PI) / period;
  const waveNumber = getWaveNumber(frequency, waveMakerDepth);
  const wavenumberAxis = waveNumber / Math.SQRT2;
  const velocityScale = frequency / (waveNumber * waveMakerDepth * Math.SQRT2);
  expect(initial[0]).toBeCloseTo(amplitude * Math.cos(phase - wavenumberAxis * 3), 7);
  expect(initial[1]).toBeCloseTo(
    amplitude * Math.cos(phase - wavenumberAxis * 4.5) * velocityScale,
    7
  );
  expect(initial[2]).toBeCloseTo(initial[1], 7);
  expect(initial[5]).toBe(0);
  expect(initial.slice(8, 16)).toEqual(new Float32Array(8));
  expect(initial[6]).not.toBe(0);
  expect(initial[4 * width + 2]).toBe(0);
});

it('starts at full incident amplitude inside the maker without waiting for a ramp', () => {
  const grid = makeGPURasterMetadata({width: 180, height: 2, cellSize: 2});
  const elevation = new Float32Array(grid.width * grid.height).fill(-5);
  const waveMakerDepth = 5;
  const period = 6;
  const timeStep = 0.05;
  const stepsPerPeriod = Math.round(period / timeStep);
  const components = Float32Array.of(0.04, period, 270, 0.7);
  const initialState = buildNearshoreWavesInitialState({
    grid,
    elevation,
    components,
    waveMakerDepth
  });
  const common = {
    grid,
    elevation,
    maximumDepth: 6,
    waveMakerSide: 'west' as const,
    spongeWidth: 40,
    solidSides: ['first-row', 'last-row'] as const,
    gauges: {cells: Uint32Array.of(8), sampleCapacity: stepsPerPeriod}
  };
  const frame = {timeStep, components, waveMakerDepth, componentCount: 1};
  const full = computeNearshoreWavesOnCPU({
    ...common,
    initialState,
    frames: [{...frame, steps: stepsPerPeriod}]
  });
  const ramped = computeNearshoreWavesOnCPU({
    ...common,
    frames: [{...frame, rampDuration: 6 * period, steps: 10 * stepsPerPeriod}]
  });
  const rms = Math.sqrt(
    full.gauges!.surfaceElevation.reduce(
      (sum, value, sample) => sum + (value - ramped.gauges!.surfaceElevation[sample]) ** 2,
      0
    ) / stepsPerPeriod
  );
  expect(full.unstable || ramped.unstable).toBe(false);
  console.log(`full-start first cycle vs settled long-ramp cycle: RMS ${rms.toFixed(6)} m`);
  expect(rms / components[0]).toBeLessThan(0.08);
});

it('accepts the thin-film discharge that previously trips CFL and limits the stored momentum', () => {
  const grid = makeGPURasterMetadata({width: 8, height: 2, cellSize: 3});
  const configuration = resolveNearshoreWavesOptions('nearshore-waves', grid, {maximumDepth: 23});
  const model = new MadsenSorensenStep(configuration);
  const depth = 0.11;
  const discharge = 4;
  const timeStep = 0.05;
  const oldFilmDepth = 0.05 * configuration.cellSize;
  const oldSpeed = (2 * depth * discharge) / (depth ** 2 + oldFilmDepth ** 2);
  expect(
    ((oldSpeed + Math.sqrt(WAVE_GRAVITY * depth)) * timeStep) / configuration.cellSize
  ).toBeGreaterThan(0.4);
  expect(model.speed(depth, discharge)).toBeCloseTo(
    (Math.SQRT2 * depth * discharge) / Math.sqrt(depth ** 4 + 0.3 ** 4),
    10
  );
  model.bed.fill(0);
  for (let row = 0; row < grid.height; row++) {
    const offset = (row * grid.width + 4) * WAVE_STATE_STRIDE;
    model.base[offset] = depth;
    model.base[offset + 1] = discharge;
  }
  const parameters = getGPUNearshoreWavesParameterValues({timeStep}, grid);
  expect(model.advance(0, parameters, [])).toBe(true);
  const momentum = model.next[4 * WAVE_STATE_STRIDE + 1];
  expect(Math.abs(momentum)).toBeLessThan(0.5);
  let totalDepth = 0;
  for (let offset = 0; offset < model.next.length; offset += WAVE_STATE_STRIDE) {
    totalDepth += model.next[offset];
  }
  expect(totalDepth).toBeCloseTo(grid.height * depth, 10);
});

it('resolves solitary run-up on a 1:20 beach against the Synolakis law', () => {
  const cellSize = 0.125;
  const width = 576;
  const grid = makeGPURasterMetadata({width, height: 2, cellSize});
  const depth = 1;
  const amplitude = 0.02;
  const shoreline = 60;
  const slope = 1 / 20;
  const elevation = Float32Array.from({length: grid.width * grid.height}, (_, cell) =>
    Math.max(-depth, (((cell % width) + 0.5) * cellSize - shoreline) * slope)
  );
  const initialState = new Float32Array(4 * elevation.length);
  const inverseWidth = Math.sqrt((3 * amplitude) / (4 * depth ** 3));
  const profile = (position: number) => amplitude / Math.cosh((position - 22) * inverseWidth) ** 2;
  const waveSpeed = Math.sqrt(WAVE_GRAVITY * (depth + amplitude));
  for (let cell = 0; cell < elevation.length; cell++) {
    if (elevation[cell] >= 0) continue;
    initialState[4 * cell] = profile(((cell % width) + 0.5) * cellSize);
    const face = profile(((cell % width) + 1) * cellSize);
    initialState[4 * cell + 1] = (waveSpeed * face) / (depth + face);
  }
  const model = new CPUWaveModel(
    resolveNearshoreWavesOptions('nearshore-waves', grid, {maximumDepth: 1.1}),
    elevation
  );
  model.reset(0, initialState);
  const parameters = getGPUNearshoreWavesParameterValues({timeStep: 0.011, manning: 0}, grid);
  let runUp = 0;
  let maximumCurrent = 0;
  for (let step = 0; step < 3000; step++) {
    if (!model.step(parameters, [])) throw new Error(`Solitary run-up failed at step ${step}`);
    for (let cell = 0; cell < width; cell++) {
      if (!model.isWet(cell)) continue;
      runUp = Math.max(runUp, elevation[cell]);
      maximumCurrent = Math.max(maximumCurrent, Math.abs(model.getCellVelocity(cell)[0]));
    }
  }
  const reference = 2.831 * Math.sqrt(1 / slope) * amplitude ** 1.25;
  console.log(
    `solitary swash: run-up ${runUp.toFixed(5)} m, reference ${reference.toFixed(5)} m, max current ${maximumCurrent.toFixed(3)} m/s`
  );
  expect(Math.abs(runUp / reference - 1)).toBeLessThan(0.25);
});

it.each([
  {cellSize: 6.73, timeStep: 0.105, periods: 15},
  {cellSize: 3, timeStep: 0.05, periods: 15},
  {cellSize: 0.5, timeStep: 0.06, periods: 300}
])('keeps swash stable for $periods periods on $cellSize m cells', ({
  cellSize,
  timeStep,
  periods
}) => {
  const fieldScale = cellSize > 1;
  const depth = fieldScale ? 21 : 0.7;
  const period = fieldScale ? 12 : 4;
  const amplitude = fieldScale ? 1.1 : 0.055;
  const slope = fieldScale ? 1 / 35 : 1 / 20;
  const shelf = fieldScale ? 470 : 28;
  const shelfToe = fieldScale ? 315 : shelf;
  const width = Math.ceil((shelf + (depth + 3 * amplitude) / slope) / cellSize);
  const grid = makeGPURasterMetadata({width, height: 2, cellSize});
  const elevation = Float32Array.from({length: grid.width * grid.height}, (_, cell) => {
    const x = ((cell % width) + 0.5) * cellSize;
    const bed = -depth + (x - shelf) * slope;
    return Math.max(
      -depth,
      bed + (fieldScale ? 8 * Math.min(1, Math.max(0, (x - shelfToe) / (shelf - shelfToe))) : 0)
    );
  });
  const components = Float32Array.of(amplitude, period, 270, 0.7);
  const initialState = buildNearshoreWavesInitialState({
    grid,
    elevation,
    components,
    waveMakerDepth: depth
  });
  const configuration = resolveNearshoreWavesOptions('nearshore-waves', grid, {
    maximumDepth: fieldScale ? 23 : 0.95,
    waveMakerSide: 'west',
    spongeWidth: fieldScale ? 41 : 25,
    solidSides: ['east', 'first-row', 'last-row']
  });
  const model = new CPUWaveModel(configuration, elevation);
  const parameters = getGPUNearshoreWavesParameterValues(
    {
      timeStep,
      waveMakerDepth: depth,
      componentCount: 1,
      breakingThreshold: 0.28
    },
    grid
  );
  const incident = resolveNearshoreComponents(components, 1, parameters[2], grid)!;
  model.reset(0, initialState);
  let maximumCurrent = 0;
  let filmCurrent = 0;
  let runUp = 0;
  const steps = Math.ceil((period * periods) / timeStep);
  for (let step = 0; step < steps; step++) {
    if (!model.step(parameters, incident))
      throw new Error(`Swash failed at ${model.time.toFixed(2)} s (step ${step})`);
    for (let cell = 0; cell < width; cell++) {
      if (!model.isWet(cell)) continue;
      const current = Math.abs(model.getCellVelocity(cell)[0]);
      maximumCurrent = Math.max(maximumCurrent, current);
      if (model.surface[cell] - model.bed[cell] < 0.3) filmCurrent = Math.max(filmCurrent, current);
      runUp = Math.max(runUp, elevation[cell]);
    }
  }
  console.log(
    `${cellSize} m: ${model.time.toFixed(1)} s, run-up ${runUp.toFixed(3)} m, max current ${maximumCurrent.toFixed(3)} m/s, under 0.3 m ${filmCurrent.toFixed(3)} m/s`
  );
  expect(runUp).toBeGreaterThan(0);
  expect(filmCurrent).toBeLessThan(fieldScale ? 6 : 2.5);
}, 120000);
