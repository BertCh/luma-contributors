// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  CPUWaveModel,
  resolveNearshoreComponents
} from '../../../src/raster-analysis/nearshore-waves/cpu-wave-model';
import {
  computeNearshoreWavesOnCPU,
  getGPUNearshoreWavesParameterValues
} from '../../../src/raster-analysis/nearshore-waves/index';
import {
  MADSEN_SORENSEN_DISPERSION,
  MADSEN_SORENSEN_INERTIA,
  MadsenSorensenStep,
  WAVE_STATE_STRIDE
} from '../../../src/raster-analysis/nearshore-waves/ms-wave-step';
import {resolveNearshoreWavesOptions} from '../../../src/raster-analysis/nearshore-waves/nearshore-waves-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {measureNearshoreStripReflection} from './sponge-fixture';

it('packs the calibrated onset by physical cell size and keeps explicit onset values', () => {
  for (const [cellSize, onset] of [
    [1, 0.35],
    [2, 0.35],
    [3, 0.315],
    [4, 0.28],
    [5, 0.28]
  ]) {
    const grid = makeGPURasterMetadata({width: 8, height: 8, cellSize});
    expect(getGPUNearshoreWavesParameterValues({}, grid)[5]).toBe(Math.fround(onset));
    expect(getGPUNearshoreWavesParameterValues({breakingThreshold: 0.6}, grid)[5]).toBe(
      Math.fround(0.6)
    );
  }
});

it.each([
  0.5, 1.5, 3
])('matches axis and diagonal Madsen–Sørensen speed at kh=%s', relativeDepth => {
  for (const diagonal of [false, true]) {
    const width = diagonal ? 34 : 24;
    const height = diagonal ? 34 : 6;
    const waveNumberColumn = (2 * Math.PI) / width;
    const waveNumberRow = diagonal ? (2 * Math.PI) / height : 0;
    const waveNumber = Math.hypot(waveNumberColumn, waveNumberRow);
    const depth = relativeDepth / waveNumber;
    const maximumDepth = depth * 1.025;
    const grid = makeGPURasterMetadata({width, height});
    const elevation = new Float32Array(width * height).fill(-depth);
    const initial = new Float32Array(4 * elevation.length);
    const basis = Float64Array.from(
      elevation,
      (_, cell) =>
        Math.cos(waveNumberColumn * ((cell % width) + 0.5)) *
        Math.cos(waveNumberRow * (Math.floor(cell / width) + 0.5))
    );
    for (const [cell, value] of basis.entries()) initial[4 * cell] = 0.00001 * depth * value;
    const squared = relativeDepth ** 2;
    const speed = Math.sqrt(
      (WAVE_GRAVITY * depth * (1 + MADSEN_SORENSEN_DISPERSION * squared)) /
        (1 + MADSEN_SORENSEN_INERTIA * squared)
    );
    const expectedPeriod = (2 * Math.PI) / (waveNumber * speed);
    const periodSteps = Math.ceil((expectedPeriod * Math.sqrt(WAVE_GRAVITY * maximumDepth)) / 0.28);
    const timeStep = Math.fround(expectedPeriod / periodSteps);
    const parameters = getGPUNearshoreWavesParameterValues({timeStep}, grid);
    const model = new CPUWaveModel(
      resolveNearshoreWavesOptions('nearshore-waves', grid, {maximumDepth}),
      elevation
    );
    model.reset(0, initial);
    const crossings: number[] = [];
    let previous = basis.reduce((sum, value) => sum + value ** 2, 0) * 0.00001 * depth;
    for (let step = 0; step < 6 * periodSteps; step++) {
      if (!model.step(parameters, [])) throw new Error(`Wave trial failed at step ${step}`);
      const projection = model.surface.reduce((sum, value, cell) => sum + value * basis[cell], 0);
      if (previous > 0 && projection <= 0) {
        crossings.push((step + previous / (previous - projection)) * timeStep);
      }
      previous = projection;
    }
    expect(crossings.length).toBeGreaterThanOrEqual(5);
    const measuredPeriod =
      (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1);
    const error = expectedPeriod / measuredPeriod - 1;
    console.log(
      `kh=${relativeDepth}, ${diagonal ? 'diagonal' : 'axis'}: MS speed error ${(100 * error).toFixed(3)}%`
    );
    expect(Math.abs(error)).toBeLessThan(0.02);
  }
}, 120000);

it.each([
  1,
  NaN
])('keeps different still-water surfaces disconnected across sill elevation %s', sill => {
  const width = 12;
  const grid = makeGPURasterMetadata({width, height: width});
  const elevation = new Float32Array(width * width);
  const initialState = new Float32Array(elevation.length * 4);
  for (let cell = 0; cell < elevation.length; cell++) {
    const east = cell % width >= 6;
    const south = Math.floor(cell / width) >= 6;
    elevation[cell] = east === south ? -1 : sill;
    initialState[4 * cell] = east === south ? (east ? 0.4 : 0) : sill;
  }
  const result = computeNearshoreWavesOnCPU({
    grid,
    elevation,
    maximumDepth: 2,
    initialState,
    frames: [{timeStep: 0.05, steps: 200}]
  });
  expect(result.unstable).toBe(false);
  expect(result.surfaceElevation).toEqual(initialState.filter((_, word) => word % 4 === 0));
  expect(result.velocity.every(value => value === 0)).toBe(true);
});

it.each([1, NaN])('isolates a still lake from a moving diagonal neighbour across sill %s', sill => {
  const width = 12;
  const grid = makeGPURasterMetadata({width, height: width});
  const elevation = new Float32Array(width * width);
  const initialState = new Float32Array(4 * elevation.length);
  const stillCells: number[] = [];
  for (let cell = 0; cell < elevation.length; cell++) {
    const east = cell % width >= 6;
    const south = Math.floor(cell / width) >= 6;
    elevation[cell] = east === south ? -1 : sill;
    initialState[4 * cell] = east === south ? (east ? 0.4 : 0) : sill;
    if (!east && !south) stillCells.push(cell);
  }

  // A wave in the raised pool exercises the mixed inertia solve at the corner.
  const disturbedCell = 6 * width + 6;
  initialState[4 * disturbedCell] = 0.42;
  for (const steps of [1, 200]) {
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      initialState,
      maximumDepth: 2,
      frames: [{timeStep: 0.05, steps}]
    });
    expect(result.unstable).toBe(false);
    expect(result.surfaceElevation[disturbedCell]).not.toBe(initialState[4 * disturbedCell]);
    for (const cell of stillCells) {
      expect(result.surfaceElevation[cell]).toBe(0);
      expect(result.velocity[2 * cell]).toBe(0);
      expect(result.velocity[2 * cell + 1]).toBe(0);
      expect(result.wet[cell]).toBe(1);
    }
  }
});

it('weights breaker age by resolved transport in both grid directions', () => {
  const width = 7;
  const grid = makeGPURasterMetadata({width, height: width});
  const operator = new MadsenSorensenStep(
    resolveNearshoreWavesOptions('nearshore-waves', grid, {maximumDepth: 3})
  );
  operator.bed.fill(-2);
  const state = operator as unknown as {stage: Float64Array; getBreakerAge(cell: number): number};
  const centre = 3 * width + 3;
  const offset = WAVE_STATE_STRIDE * centre;
  operator.base[WAVE_STATE_STRIDE * (centre - 1) + 3] = 4;
  state.stage[offset + 1] = 1e-12;
  expect(state.getBreakerAge(centre)).toBe(0);
  state.stage[offset + 2] = 1;
  expect(state.getBreakerAge(centre)).toBeLessThan(1e-9);
  state.stage[offset + 1] = 1;
  expect(state.getBreakerAge(centre)).toBe(2);
  state.stage[offset + 2] = 1e-12;
  expect(state.getBreakerAge(centre)).toBeCloseTo(4, 9);
  state.stage[offset + 1] = -1;
  expect(state.getBreakerAge(centre)).toBe(0);
});

it('solves an oblique two-row maker RHS with the full coupled schedule', () => {
  const width = 24;
  const grid = makeGPURasterMetadata({width, height: 2});
  const elevation = new Float32Array(width * 2).fill(-1);
  const configuration = resolveNearshoreWavesOptions('nearshore-waves', grid, {
    maximumDepth: 2,
    waveMakerSide: 'west',
    solidSides: ['first-row', 'last-row'],
    spongeWidth: 6
  });
  const parameters = getGPUNearshoreWavesParameterValues(
    {
      timeStep: 0.05,
      componentCount: 1,
      waveMakerDepth: 1
    },
    grid
  );
  const components = resolveNearshoreComponents(Float32Array.of(0.3, 3, 245, 0), 1, 1, grid)!;
  const actual = new CPUWaveModel(configuration, elevation);
  const reference = new CPUWaveModel(configuration, elevation);
  const operator = reference as unknown as {equations: {isSymmetricChannel(): boolean}};
  operator.equations.isSymmetricChannel = () => false;
  actual.reset(0);
  reference.reset(0);
  expect(actual.step(parameters, components)).toBe(true);
  expect(reference.step(parameters, components)).toBe(true);
  expect(actual.surface).toEqual(reference.surface);
  for (let cell = 0; cell < elevation.length; cell++) {
    expect(actual.getCellVelocity(cell)).toEqual(reference.getCellVelocity(cell));
  }
});

it('reduces reflections at both strips when the 8 s wave has room to relax', () => {
  const narrow = measureNearshoreStripReflection(8, 0.5);
  const wide = measureNearshoreStripReflection(8, 1.5, true);
  for (const side of ['open', 'maker'] as const) {
    expect(narrow[side]).toBeGreaterThan(0.04);
    expect(wide[side]).toBeLessThan(0.004);
    expect(wide[side]).toBeLessThan(narrow[side] / 15);
  }
}, 120000);
