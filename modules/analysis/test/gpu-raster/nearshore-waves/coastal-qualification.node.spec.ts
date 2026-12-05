// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeNearshoreWavesOnCPU} from '../../../src/raster-analysis/nearshore-waves/index';
import {
  MAIN_INERTIA,
  MADSEN_SORENSEN_DISPERSION,
  MADSEN_SORENSEN_INERTIA,
  PHASE_INERTIA
} from '../../../src/raster-analysis/nearshore-waves/ms-wave-step';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getWaveNumber,
  WAVE_GRAVITY
} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {getBerkhoffHeights, makeBerkhoffPeakFixture} from './berkhoff-fixture';

const CHANNEL_WALLS = ['first-row', 'last-row'] as const;
const FULL_CIRCLE = 2 * Math.PI;

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function getHarmonic(
  values: ArrayLike<number>,
  stride: number,
  start: number,
  count: number,
  samplesPerPeriod: number,
  order = 1
) {
  let cosine = 0;
  let sine = 0;
  for (let sample = 0; sample < count; sample++) {
    const phase = (FULL_CIRCLE * order * sample) / samplesPerPeriod;
    const value = values[start + stride * sample];
    cosine += value * Math.cos(phase);
    sine += value * Math.sin(phase);
  }
  return {amplitude: (2 * Math.hypot(cosine, sine)) / count, phase: Math.atan2(sine, cosine)};
}

function runProgressiveWave(depth: number, period: number, cellSize: number, amplitude: number) {
  const waveNumber = getWaveNumber(FULL_CIRCLE / period, depth);
  const wavelength = FULL_CIRCLE / waveNumber;
  const width = Math.ceil((16 * wavelength) / cellSize);
  const maximumDepth = depth + Math.max(1, 6 * amplitude);
  const periodSteps = Math.ceil(
    (period * Math.sqrt(WAVE_GRAVITY * maximumDepth)) / (0.35 * cellSize)
  );
  const sampleCapacity = 6 * periodSteps;
  const cells = Uint32Array.from(
    {length: Math.floor((11 * wavelength) / cellSize) + 1},
    (_, gauge) => Math.ceil((2.5 * wavelength) / cellSize) + gauge
  );
  const forcing = {
    timeStep: period / periodSteps,
    waveMakerDepth: depth,
    rampDuration: 5 * period,
    componentCount: 1,
    components: Float32Array.of(amplitude, period, 270, 0.4)
  };
  const result = computeNearshoreWavesOnCPU({
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: new Float32Array(2 * width).fill(-depth),
    maximumDepth,
    waveMakerSide: 'west',
    spongeWidth: Math.ceil((1.5 * wavelength) / cellSize),
    solidSides: CHANNEL_WALLS,
    statistics: true,
    gauges: {cells, sampleCapacity},
    frames: [
      {...forcing, steps: 49 * periodSteps},
      {...forcing, steps: sampleCapacity, resetStatistics: true, accumulateStatistics: true}
    ]
  });
  expect(result.unstable).toBe(false);
  expect(result.gauges!.cursor[1]).toBe(sampleCapacity);
  const harmonics = Array.from(cells, (_, gauge) =>
    getHarmonic(result.gauges!.surfaceElevation, cells.length, gauge, sampleCapacity, periodSteps)
  );
  return {result, harmonics, wavelength, waveNumber, cells};
}

it('transmits 2 m, 12 s swell through 10 m depth over eleven wavelengths with <4% loss', () => {
  const cellSize = 4;
  const {result, harmonics, wavelength, cells} = runProgressiveWave(10, 12, cellSize, 1);
  const window = Math.round(wavelength / cellSize);
  const rms = Array.from(cells, cell => result.statistics!.significantHeight[cell] / 4);
  const fundamental = harmonics.map(value => value.amplitude);
  const getChange = (values: number[]) =>
    mean(values.slice(-window)) / mean(values.slice(0, window)) - 1;
  const rmsChange = getChange(rms);
  const fundamentalChange = getChange(fundamental);
  console.log(
    `transmission: RMS ${(100 * rmsChange).toFixed(2)}%, fundamental ${(100 * fundamentalChange).toFixed(2)}%`
  );
  expect(harmonics[0].amplitude).toBeGreaterThan(0.85);
  expect(Array.from(cells).every(cell => result.statistics!.breakingShare[cell] === 0)).toBe(true);
  expect(Math.abs(rmsChange)).toBeLessThan(0.04);
  expect(Math.abs(fundamentalChange)).toBeLessThan(0.04);
}, 60000);

it.each([
  0.5, 1.5, 3
])('keeps the kh=%s phase drift below 45 degrees over eleven wavelengths', relativeDepth => {
  const depth = 10;
  const waveNumber = relativeDepth / depth;
  const period = FULL_CIRCLE / Math.sqrt(WAVE_GRAVITY * waveNumber * Math.tanh(relativeDepth));
  const cellSize = FULL_CIRCLE / (24 * waveNumber);
  const {harmonics, waveNumber: airyWaveNumber} = runProgressiveWave(
    depth,
    period,
    cellSize,
    0.0001
  );
  let previousPhase = harmonics[0].phase;
  let covariance = 0;
  let variance = 0;
  const midpoint = (harmonics.length - 1) / 2;
  for (const [index, harmonic] of harmonics.entries()) {
    const phase =
      previousPhase +
      Math.atan2(
        Math.sin(harmonic.phase - previousPhase),
        Math.cos(harmonic.phase - previousPhase)
      );
    const position = (index - midpoint) * cellSize;
    covariance += position * phase;
    variance += position ** 2;
    previousPhase = phase;
  }
  const measuredWaveNumber = covariance / variance;
  const driftDegrees =
    ((measuredWaveNumber - airyWaveNumber) * (harmonics.length - 1) * cellSize * 180) / Math.PI;
  console.log(
    `kh=${relativeDepth}: fitted phase drift ${driftDegrees.toFixed(2)}° over ${((harmonics.length - 1) / 24).toFixed(2)} wavelengths`
  );
  expect(Math.abs(driftDegrees)).toBeLessThan(45);
}, 60000);

function getBoundCoefficient(depth: number, relativeDepth: number, extraInertia: number) {
  const inertia = (value: number) =>
    1 + MADSEN_SORENSEN_INERTIA * value ** 2 + extraInertia * value ** 4;
  const ratio = (value: number) => (1 + MADSEN_SORENSEN_DISPERSION * value ** 2) / inertia(value);
  return (
    (0.25 + 0.5 * ratio(relativeDepth)) /
    (depth * inertia(2 * relativeDepth) * (ratio(relativeDepth) - ratio(2 * relativeDepth)))
  );
}

it.each([
  0.5, 1, 1.5
])('transports the bound second harmonic of weak swell at kh=%s', relativeDepth => {
  const depth = 2;
  const waveNumber = relativeDepth / depth;
  const wavelength = FULL_CIRCLE / waveNumber;
  const samplesPerWave = 48;
  const cellSize = wavelength / samplesPerWave;
  const width = 11 * samplesPerWave;
  const amplitude = 0.005 * depth;
  const extraInertia = MAIN_INERTIA * PHASE_INERTIA;
  const speed = Math.sqrt(
    (WAVE_GRAVITY * depth * (1 + MADSEN_SORENSEN_DISPERSION * relativeDepth ** 2)) /
      (1 + MADSEN_SORENSEN_INERTIA * relativeDepth ** 2 + extraInertia * relativeDepth ** 4)
  );
  const corrected = getBoundCoefficient(depth, relativeDepth, extraInertia);
  const ordinary = getBoundCoefficient(depth, relativeDepth, 0);
  const hyperbolicTangent = Math.tanh(relativeDepth);
  const stokes = (waveNumber * (3 - hyperbolicTangent ** 2)) / (4 * hyperbolicTangent ** 3);
  const surface = (position: number) =>
    amplitude * Math.cos(waveNumber * position) +
    corrected * amplitude ** 2 * Math.cos(2 * waveNumber * position);
  const initialState = new Float32Array(8 * width);
  for (let cell = 0; cell < 2 * width; cell++) {
    const column = cell % width;
    const faceSurface = surface((column + 1) * cellSize);
    initialState[4 * cell] = surface((column + 0.5) * cellSize);
    initialState[4 * cell + 1] = (speed * faceSurface) / (depth + faceSurface);
  }
  const period = wavelength / speed;
  const steps = Math.ceil(
    (2 * period * Math.sqrt(WAVE_GRAVITY * 1.02 * depth)) / (0.25 * cellSize)
  );
  const result = computeNearshoreWavesOnCPU({
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: new Float32Array(2 * width).fill(-depth),
    initialState,
    maximumDepth: depth * 1.02,
    frames: [{timeStep: (2 * period) / steps, steps}]
  });
  expect(result.unstable).toBe(false);
  const fundamental = getHarmonic(
    result.surfaceElevation,
    1,
    5 * samplesPerWave,
    samplesPerWave,
    samplesPerWave
  );
  const second = getHarmonic(
    result.surfaceElevation,
    1,
    5 * samplesPerWave,
    samplesPerWave,
    samplesPerWave,
    2
  );
  const measured = second.amplitude / fundamental.amplitude ** 2;
  console.log(
    `bound harmonic kh=${relativeDepth}: measured ${measured.toFixed(5)}, phase-extended MS ${corrected.toFixed(5)}, MS ${ordinary.toFixed(5)}, Stokes ${stokes.toFixed(5)} 1/m`
  );
  expect(Math.abs(measured / corrected - 1)).toBeLessThan(0.12);
  expect(Math.abs(measured / ordinary - 1)).toBeLessThan(0.18);
  if (relativeDepth === 0.5) expect(Math.abs(measured / stokes - 1)).toBeLessThan(0.16);
}, 60000);

it('reproduces Ting and Kirby spilling onset, breaker height and setup on the 1:35 beach', () => {
  // Ting and Kirby, CACR-94-20 §3.1 and Table 1. Apply 25:1 Froude length scaling.
  const measured = {
    incidentHeight: 0.125,
    breakerPosition: 6.4,
    breakerDepth: 0.196,
    breakerHeight: 0.1625,
    setupPosition: 11.5
  };
  const scale = 25;
  const laboratoryCellSize = 0.08;
  const period = 2 * Math.sqrt(scale);
  const cellSize = laboratoryCellSize * scale;
  const width = Math.round(31 / laboratoryCellSize);
  const maximumDepth = 0.65 * scale;
  const depth = (column: number) =>
    Math.min(0.4, measured.breakerDepth - ((column + 0.5) * laboratoryCellSize - 15) / 35);
  const laboratoryPosition = (column: number) =>
    (column + 0.5) * laboratoryCellSize - 15 + measured.breakerPosition;
  const gridColumn = (position: number) =>
    Math.round((position + 15 - measured.breakerPosition) / laboratoryCellSize - 0.5);
  const periodSteps = Math.ceil(
    (period * Math.sqrt(WAVE_GRAVITY * maximumDepth)) / (0.24 * cellSize)
  );
  const sampleCapacity = 5 * periodSteps;
  const forcing = {
    timeStep: period / periodSteps,
    waveMakerDepth: 0.4 * scale,
    rampDuration: 4 * period,
    componentCount: 1,
    components: Float32Array.of(0.062 * scale, period, 270, 0),
    breakingThreshold: 0.28
  };
  const cells = Uint32Array.from({length: width}, (_, column) => column);
  const result = computeNearshoreWavesOnCPU({
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: Float32Array.from({length: 2 * width}, (_, cell) => -scale * depth(cell % width)),
    maximumDepth,
    waveMakerSide: 'west',
    spongeWidth: Math.round(4 / laboratoryCellSize),
    solidSides: [...CHANNEL_WALLS, 'east'],
    gauges: {cells, sampleCapacity},
    statistics: true,
    frames: [
      {...forcing, steps: 55 * periodSteps},
      {...forcing, steps: sampleCapacity, resetStatistics: true, accumulateStatistics: true}
    ]
  });
  expect(result.unstable).toBe(false);
  const heights = getBerkhoffHeights(result.gauges!.surfaceElevation, width, periodSteps, scale);
  const incidentHeight = heights[Math.floor(6 / laboratoryCellSize)];
  const breakerHeight = heights[gridColumn(measured.breakerPosition)];
  const onsetColumn = cells.find(
    column => depth(column) < 0.4 && result.statistics!.breakingShare[column] >= 0.02
  );
  const onsetPosition = laboratoryPosition(onsetColumn ?? Infinity);
  const setupColumn = gridColumn(measured.setupPosition);
  const setup = mean(
    Array.from(
      {length: sampleCapacity},
      (_, sample) => result.gauges!.surfaceElevation[sample * width + setupColumn] / scale
    )
  );
  console.log(
    `Ting–Kirby: incident H=${incidentHeight.toFixed(5)} m, onset x=${onsetPosition.toFixed(2)} m, breaker H=${breakerHeight.toFixed(5)} m, setup=${setup.toFixed(5)} m`
  );
  expect(Math.abs(incidentHeight / measured.incidentHeight - 1)).toBeLessThan(0.03);
  expect(Math.abs(onsetPosition - measured.breakerPosition)).toBeLessThan(
    0.1 * 35 * measured.breakerDepth
  );
  expect(Math.abs(breakerHeight / measured.breakerHeight - 1)).toBeLessThan(0.15);
  expect(setup).toBeGreaterThan(0);
  expect(heights[setupColumn]).toBeLessThan(0.5 * breakerHeight);
}, 120000);

// Run the full basin at laboratory resolution outside the fast Node checks.
it.runIf(process.env['COAST07_BERKHOFF'] === '1')(
  'compares both Berkhoff focus peaks to the measured heights within 20%',
  () => {
    const {
      grid,
      elevation,
      options,
      start,
      periodSteps,
      heightIncident,
      gauges,
      sections,
      upstreamCount
    } = makeBerkhoffPeakFixture(0.125);
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      ...options,
      gauges,
      frames: [{...start, steps: 60 * periodSteps}]
    });
    expect(result.unstable).toBe(false);
    const heights = getBerkhoffHeights(
      result.gauges!.surfaceElevation,
      gauges.cells.length,
      periodSteps,
      heightIncident
    );
    const incident = mean(Array.from(heights.subarray(0, upstreamCount)));
    expect(Math.abs(incident - 1)).toBeLessThan(0.05);
    for (const measured of sections) {
      const peak = Math.max(...heights.subarray(measured.start, measured.end));
      console.log(
        `Berkhoff section ${measured.section}: peak H/H0 ${peak.toFixed(3)} vs ${measured.normalizedHeight}; offshore H/H0 ${incident.toFixed(3)}`
      );
      expect.soft(Math.abs(peak / measured.normalizedHeight - 1)).toBeLessThan(0.2);
    }
  },
  1800000
);
