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
import {
  addBerkhoffSection3Probes,
  BERKHOFF_SECTION_3_OBSERVATIONS,
  getBerkhoffHeights,
  getBerkhoffProbe,
  getBerkhoffProbeSamples,
  makeBerkhoffPeakFixture,
  makeBerkhoffSection3Errors
} from './berkhoff-fixture';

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
  // Classical Madsen–Sørensen B = 1/15 gives inertia 1/3 + B = 2/5.
  const inertia = (value: number) => 1 + (2 / 5) * value ** 2 + extraInertia * value ** 4;
  const ratio = (value: number) => (1 + value ** 2 / 15) / inertia(value);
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
  const timeStep = (2 * period) / steps;
  const result = computeNearshoreWavesOnCPU({
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: new Float32Array(2 * width).fill(-depth),
    initialState,
    maximumDepth: depth * 1.02,
    frames: [{timeStep, steps}]
  });
  expect(result.unstable).toBe(false);
  // These few hundred additions of one packed float32 value are exact in float64.
  expect(result.time).toBe(steps * Math.fround(timeStep));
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

  // Away from the walls, the second snapshot must move at the independently computed
  // Airy phase speed. A static surface is more than 2 radians off at this time.
  const laterSteps = Math.round(1.1875 * steps);
  const later = computeNearshoreWavesOnCPU({
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: new Float32Array(2 * width).fill(-depth),
    initialState,
    maximumDepth: depth * 1.02,
    frames: [{timeStep, steps: laterSteps}]
  });
  expect(later.unstable).toBe(false);
  const airyFrequency = Math.sqrt(9.80665 * waveNumber * Math.tanh(waveNumber * depth));
  const elapsed = laterSteps * Math.fround(timeStep);
  expect(later.time).toBe(elapsed);
  const frozen = initialState.filter((_, word) => word % 4 === 0);
  const getPhaseError = (phase: number, start: number, order: number) => {
    const expected =
      order * (airyFrequency * elapsed - (FULL_CIRCLE * (start + 0.5)) / samplesPerWave);
    const error = phase - expected;
    return Math.abs(Math.atan2(Math.sin(error), Math.cos(error)));
  };
  for (const position of [4.25, 6.375]) {
    const start = Math.round(position * samplesPerWave);
    const first = getHarmonic(later.surfaceElevation, 1, start, samplesPerWave, samplesPerWave);
    const frozenFirst = getHarmonic(frozen, 1, start, samplesPerWave, samplesPerWave);
    // 0.16 radians allows ~1% dispersion error across 2.375 cycles.
    expect(getPhaseError(first.phase, start, 1)).toBeLessThan(0.16);
    expect(getPhaseError(frozenFirst.phase, start, 1)).toBeGreaterThan(0.16);
  }
  const phaseSite = Math.round(4.25 * samplesPerWave);
  const firstLater = getHarmonic(
    later.surfaceElevation,
    1,
    phaseSite,
    samplesPerWave,
    samplesPerWave
  );
  const secondLater = getHarmonic(
    later.surfaceElevation,
    1,
    phaseSite,
    samplesPerWave,
    samplesPerWave,
    2
  );
  const frozenSecond = getHarmonic(frozen, 1, phaseSite, samplesPerWave, samplesPerWave, 2);
  // A bound harmonic advances at twice the fundamental phase, doubling its phase allowance.
  expect(getPhaseError(secondLater.phase, phaseSite, 2)).toBeLessThan(2 * 0.16);
  expect(getPhaseError(frozenSecond.phase, phaseSite, 2)).toBeGreaterThan(2 * 0.16);
  const laterCoefficient = secondLater.amplitude / firstLater.amplitude ** 2;
  expect(Math.abs(laterCoefficient / ordinary - 1)).toBeLessThan(0.18);
  if (relativeDepth === 0.5) expect(Math.abs(laterCoefficient / stokes - 1)).toBeLessThan(0.16);

  const secondSite = 6 * samplesPerWave;
  const siteFundamental = getHarmonic(
    result.surfaceElevation,
    1,
    secondSite,
    samplesPerWave,
    samplesPerWave
  );
  const siteHarmonic = getHarmonic(
    result.surfaceElevation,
    1,
    secondSite,
    samplesPerWave,
    samplesPerWave,
    2
  );
  const coefficient = siteHarmonic.amplitude / siteFundamental.amplitude ** 2;
  expect(Math.abs(coefficient / ordinary - 1)).toBeLessThan(0.18);
  if (relativeDepth === 0.5) expect(Math.abs(coefficient / stokes - 1)).toBeLessThan(0.16);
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

it('interpolates Berkhoff wave time series at the signed instrument coordinates', () => {
  const grid = makeGPURasterMetadata({width: 7, height: 5, origin: [2, 3]});
  const east = 5.25;
  const ordinate = 0.125;
  const {cells, weights} = getBerkhoffProbe(grid, east, ordinate);
  expect(cells).toEqual([16, 17, 23, 24]);
  // A bilinear field is reproduced at the exact coordinate before extrema are taken.
  // The time-dependent spatial term gives opposite crest phases in parts of the raster.
  const field = (x: number, y: number, sample: number) =>
    2 * x + 3 * y + (x * y - 0.25) * [1, 0, -1, 0][sample];
  const series = Float32Array.from({length: 4 * cells.length}, (_, word) => {
    const cell = cells[word % cells.length];
    return field(2.5 + (cell % 7), 2.5 - Math.floor(cell / 7), Math.floor(word / cells.length));
  });
  const interpolated = getBerkhoffProbeSamples(series, cells.length, [
    {ordinate, slots: [0, 1, 2, 3], weights}
  ]);
  expect(Array.from(interpolated)).toEqual(
    Array.from({length: 4}, (_, sample) => field(east, -ordinate, sample))
  );
  expect(getBerkhoffHeights(interpolated, 1, 4, 2)[0]).toBe(0.25 + east * ordinate);
});

it('rejects a stronger Berkhoff lobe outside the central instrument positions', () => {
  const grid = makeGPURasterMetadata({width: 8, height: 48, cellSize: 0.25, origin: [4, 6]});
  const {cells, probes} = addBerkhoffSection3Probes(grid, []);
  const strongestOrdinate = 4.125;
  const samples = Float32Array.from({length: 4 * cells.length}, (_, word) => {
    const row = Math.floor(cells[word % cells.length] / grid.width);
    const ordinate = -6 + (row + 0.5) / 4;
    const central = 2.20744 * Math.exp(-(((ordinate - 0.233874) / 0.88) ** 2));
    const offshoreLobe = 2.55 * Math.max(0, 1 - Math.abs(ordinate - strongestOrdinate) / 0.5);
    const phase = [1, 0, -1, 0][Math.floor(word / cells.length)];
    return 0.5 * Math.max(central, offshoreLobe) * phase;
  });
  const {observations, peakOrdinate, peakHeight} = makeBerkhoffSection3Errors(
    samples,
    cells.length,
    probes,
    4,
    1
  );
  for (const observation of observations) expect(observation.relativeError).toBeLessThan(0.2);
  expect(peakOrdinate).toBe(strongestOrdinate);
  expect(peakHeight).toBe(Math.fround(2.55));
  expect(Math.abs(peakHeight / BERKHOFF_SECTION_3_OBSERVATIONS[1].height - 1)).toBeLessThan(0.2);
  expect(Math.abs(peakOrdinate - BERKHOFF_SECTION_3_OBSERVATIONS[1].ordinate)).toBeGreaterThan(
    0.25
  );
});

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
      probes,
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
    const {observations, peakOrdinate, peakHeight} = makeBerkhoffSection3Errors(
      result.gauges!.surfaceElevation,
      gauges.cells.length,
      probes,
      periodSteps,
      heightIncident
    );
    expect(result.gauges!.cursor).toEqual(Uint32Array.of(0, 5 * periodSteps));
    for (const observation of observations) {
      console.log(
        `Berkhoff section 3 at plotted y=${observation.ordinate}: H/H0 ${observation.measured.toFixed(3)} vs ${observation.height}`
      );
      expect.soft(observation.relativeError).toBeLessThan(0.2);
    }
    const observedPeak = BERKHOFF_SECTION_3_OBSERVATIONS[1];
    expect.soft(Math.abs(peakHeight / observedPeak.height - 1)).toBeLessThan(0.2);
    // The nearest neighboring digitized observations localize the measured peak to ~0.25 m.
    expect.soft(Math.abs(peakOrdinate - observedPeak.ordinate)).toBeLessThan(0.25);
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
