// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import {computeBesselJZeros, MATERIALS} from '../../src/modal-analysis/index';
import {computeMarimbaBarWidth} from '../../src/physical-synthesis/index';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import * as modalResonatorBank from '../../src/physical-synthesis/modal-resonator-bank';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {
  type PercussionInstrument,
  createMarimbaBar,
  createTimpani,
  createTubularBell
} from '../../src/physical-synthesis/percussion-instruments';
import {
  createFreeFreeBarModel,
  createTimpaniModel
} from '../../src/physical-synthesis/percussion-models';
import {AIR_DENSITY, computeModalDecayTime} from '../../src/physical-synthesis/tuning';
import {
  computeMagnitudeSpectrum,
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {measureDecayTime, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const STRIKE: ExcitationEvent = {time: 0, kind: 'strike', position: 0.5};

afterEach(() => {
  vi.restoreAllMocks();
});

function renderInstrument(
  instrument: PercussionInstrument,
  event: ExcitationEvent,
  duration: number
) {
  const start = process.cpuUsage();
  const signal = renderOffline(instrument.voice, [event], duration, SAMPLE_RATE);
  const elapsed = process.cpuUsage(start);
  const speed = (duration * 1e6) / (elapsed.user + elapsed.system);
  expect(speed).toBeGreaterThan(1);
  return {signal, speed};
}

function measureRenderedPartial(
  signal: Float32Array,
  target: number,
  start: number,
  duration: number
) {
  const peak = estimatePartialFrequency(
    sliceSeconds(signal, SAMPLE_RATE, start, duration),
    SAMPLE_RATE,
    target,
    {searchCents: 8}
  );
  expect(peak.magnitude).toBeGreaterThan(0);
  const cents = convertFrequencyRatioToCents(peak.frequency, target);
  expect(Math.abs(cents)).toBeLessThan(5);
  return cents;
}

function measureRenderedFundamental(sustain: Float32Array, target: number): number {
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: target * 0.8,
    maximumFrequency: target * 1.2
  });
  const cents = convertFrequencyRatioToCents(frequency, target);
  expect(Math.abs(cents)).toBeLessThan(5);
  const magnitude = estimatePartialFrequency(sustain, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  expect(magnitude).toBeGreaterThan(0);
  return cents;
}

test('uniform free-free bar recovers the bending frequencies and remains finite at high order', () => {
  const material = MATERIALS['wood-rosewood'];
  const model = createFreeFreeBarModel({
    length: 0.45,
    width: 0.055,
    thickness: 0.02,
    material,
    modeCount: 80,
    lengthSegments: 80,
    widthSegments: 4,
    // Keep this high-order structural regression on its original radiation model.
    stripCrossSection: 'axial-line'
  });
  const fundamental =
    (4.730041 ** 2 / (2 * Math.PI * 0.45 ** 2)) * Math.sqrt((2e10 * 0.02 ** 2) / (12 * 1100));
  expect(model.frequencies[0] / fundamental).toBeCloseTo(1, 6);
  expect(Math.abs(model.frequencies[1] / model.frequencies[0] / 2.756 - 1)).toBeLessThan(0.001);
  expect(Math.abs(model.frequencies[2] / model.frequencies[0] / 5.404 - 1)).toBeLessThan(0.001);
  expect(model.vertexCount).toBe(81 * 5);
  expect(model.radiationWeights[0]).toBe(1);
  expect(model.modeShapes.every(Number.isFinite)).toBe(true);
  const lastShapeAtEnd = model.modeShapes[(model.vertexCount - 1) * model.modeCount + 79];
  expect(Math.abs(lastShapeAtEnd)).toBeGreaterThan(1);
});

test.each([
  45, 57, 69, 81, 93
])('uniform marimba MIDI %s retains its original pitch and bending ratios', note => {
  const target = 440 * 2 ** ((note - 69) / 12);
  const instrument = createMarimbaBar(note, 'wood-rosewood', {
    tuning: 'uniform',
    beamTheory: 'euler-bernoulli'
  });
  const [first, second, third] = instrument.model.frequencies;
  expect(Math.abs(convertFrequencyRatioToCents(first, target))).toBeLessThan(0.01);
  expect(Math.abs(second / first / 2.756 - 1)).toBeLessThan(0.001);
  expect(Math.abs(third / first / 5.404 - 1)).toBeLessThan(0.001);
  const {signal, speed} = renderInstrument(instrument, STRIKE, 1.1);
  const cents = measureRenderedFundamental(sliceSeconds(signal, SAMPLE_RATE, 0.1, 1), target);
  console.log(
    `Uniform marimba MIDI ${note}: ${cents.toFixed(3)} cents, ${speed.toFixed(1)}× real time`
  );
});

test('marimba width uses the app fit and requires a finite MIDI note', () => {
  expect(computeMarimbaBarWidth(36)).toBeCloseTo(0.0709, 12);
  expect(computeMarimbaBarWidth(96)).toBeCloseTo(0.040663404403, 12);
  for (const note of [NaN, Infinity, -Infinity]) {
    expect(() => computeMarimbaBarWidth(note)).toThrow(RangeError);
  }
});

test.each([
  36, 53, 60, 72, 84, 96
])('marimba MIDI %s uses the graduated bar width and matching tube diameter', note => {
  const solveTubeLength = vi.spyOn(modalResonatorBank, 'solveTubeLength');
  const width = computeMarimbaBarWidth(note);
  const target = 440 * 2 ** ((note - 69) / 12);
  for (const beamTheory of ['timoshenko', 'euler-bernoulli'] as const) {
    const {barGeometry, model} = createMarimbaBar(note, 'wood-rosewood', {
      beamTheory
    });
    const [first, second, third] = model.frequencies;
    expect(barGeometry.width).toBe(width);
    expect(solveTubeLength).toHaveBeenLastCalledWith(first, width / 2);
    const pitchError = convertFrequencyRatioToCents(first, target);
    const secondError = convertFrequencyRatioToCents(second / first, 4);
    const thirdError = convertFrequencyRatioToCents(third / first, 10);
    console.log(
      `Marimba MIDI ${note} (${beamTheory}) errors in cents: pitch ${pitchError.toFixed(4)}, fourth ${secondError.toFixed(4)}, tenth ${thirdError.toFixed(4)}`
    );
    // The tuning solve and the rendered beam model use different element counts.
    expect(Math.abs(pitchError)).toBeLessThan(1.2);
    expect(Math.abs(secondError)).toBeLessThan(1.2);
    expect(Math.abs(thirdError)).toBeLessThan(1.2);
  }
  expect(solveTubeLength).toHaveBeenCalledTimes(2);
});

test.each([48, 60, 72])('undercut marimba MIDI %s renders the tuned partials', note => {
  const target = 440 * 2 ** ((note - 69) / 12);
  const instrument = createMarimbaBar(note, 'wood-rosewood', {modeCount: 3});
  // Move the strike near the end to excite mode two, which has a node at the
  // centre. Keep the first three modes in the render band and use shorter
  // windows for the higher partials so the attack is captured before they decay.
  const {signal} = renderInstrument(instrument, {...STRIKE, position: 0.02}, 1.1);
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 0.1, 1);
  const first = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: target * 0.8,
    maximumFrequency: target * 1.2
  });
  const second = measureMarimbaPartial(signal, 4 * target, 0.002, 0.098);
  const third = measureMarimbaPartial(signal, 10 * target, 0.001, 0.019);
  const cents = convertFrequencyRatioToCents(first, target);
  const secondRatio = second / first;
  const thirdRatio = third / first;
  console.log(
    `Undercut marimba MIDI ${note}: 1:${secondRatio.toFixed(5)}:${thirdRatio.toFixed(5)}, ${cents.toFixed(3)} cents`
  );
  expect(Math.abs(cents)).toBeLessThan(5);
  expect(Math.abs(secondRatio / 4 - 1)).toBeLessThan(0.01);
  expect(Math.abs(thirdRatio / 10 - 1)).toBeLessThan(0.01);
});

function measureMarimbaPartial(
  signal: Float32Array,
  approximateFrequency: number,
  start: number,
  duration: number
): number {
  const audio = sliceSeconds(signal, SAMPLE_RATE, start, duration);
  const peak = estimatePartialFrequency(audio, SAMPLE_RATE, approximateFrequency, {
    searchCents: convertFrequencyRatioToCents(1.04, 1)
  });
  const {magnitudes} = computeMagnitudeSpectrum(audio, {fftSize: 65536});
  const maximumMagnitude = magnitudes.reduce(
    (maximum, magnitude) => Math.max(maximum, magnitude),
    0
  );
  // Convert the periodic Hann spectrum to the same one-sided amplitude scale.
  const threshold = (4 * maximumMagnitude * 10 ** (-76 / 20)) / audio.length;
  expect(
    peak.magnitude,
    `expected a resolved peak near ${approximateFrequency} Hz`
  ).toBeGreaterThan(threshold);
  return peak.frequency;
}

test('tube length subtracts the unflanged end correction and the tube changes the bar output', () => {
  const radius = 0.025;
  expect(modalResonatorBank.solveTubeLength(440, radius)).toBeCloseTo(
    343 / (4 * 440) - 0.61 * radius,
    12
  );
  const solveTubeLength = vi.spyOn(modalResonatorBank, 'solveTubeLength');
  const withoutTube = createMarimbaBar({lengthMeters: 0.35}, 'wood-rosewood', {
    withResonatorTube: false
  });
  expect(solveTubeLength).not.toHaveBeenCalled();
  const withTube = createMarimbaBar({lengthMeters: 0.35});
  expect(withTube.barGeometry.width).toBe(0.055);
  expect(solveTubeLength).toHaveBeenLastCalledWith(withTube.model.frequencies[0], 0.055 / 2);
  const uniform = createMarimbaBar({lengthMeters: 0.35}, 'wood-rosewood', {
    tuning: 'uniform',
    beamTheory: 'euler-bernoulli'
  });
  expect(uniform.barGeometry.width).toBe(0.055);
  expect(solveTubeLength).toHaveBeenLastCalledWith(uniform.model.frequencies[0], 0.055 / 2);
  expect(withTube.model.vertexCount).toBe(65 * 5);
  expect(withTube.model.vertexPositions).toEqual(uniform.model.vertexPositions);
  expect(withTube.description).toContain(
    '0.350 m long, 0.055 m wide, quartic undercut tuned 1:4:10 with a tuned tube'
  );
  expect(uniform.description).toBe(
    `${MATERIALS['wood-rosewood'].name} bar, 0.350 m long, 0.055 m wide with a tuned tube`
  );
  const dry = renderInstrument(withoutTube, STRIKE, 0.4).signal;
  const resonant = renderInstrument(withTube, STRIKE, 0.4).signal;
  expect(resonant.some((sample, frame) => Math.abs(sample - dry[frame]) > 1e-6)).toBe(true);
  expect(withTube.voice.modeCount).toBe(withTube.model.modeCount);
});

test('tubular bell has a rendered mode four at twice the strike note', () => {
  const instrument = createTubularBell(69);
  const target = 2 * 440;
  const modelCents = convertFrequencyRatioToCents(instrument.model.frequencies[3], target);
  expect(Math.abs(modelCents)).toBeLessThan(0.1);
  const {signal, speed} = renderInstrument(
    instrument,
    {...STRIKE, kind: 'hammer', position: 0.02},
    1.1
  );
  const cents = measureRenderedPartial(signal, target, 0.1, 1);
  console.log(
    `Tubular bell: mode 4 at ${modelCents.toFixed(4)} cents in the model and ${cents.toFixed(3)} cents rendered, ${speed.toFixed(1)}× real time`
  );
});

test.each(
  Array.from({length: 13}, (_, index) => 45 + index)
)('timpani MIDI %s renders the air-loaded (1,1) mode', note => {
  const target = 440 * 2 ** ((note - 69) / 12);
  const instrument = createTimpani(note);
  const {signal, speed} = renderInstrument(instrument, {...STRIKE, position: 0.8}, 1.1);
  const cents = measureRenderedFundamental(sliceSeconds(signal, SAMPLE_RATE, 0.05, 1), target);
  console.log(`Timpani MIDI ${note}: ${cents.toFixed(3)} cents, ${speed.toFixed(1)}× real time`);
});

test('two baffled faces move the timpani partials closer to measured ratios', () => {
  const radius = 0.36;
  const surfaceDensity = 1380 * 0.00019;
  const planeWaveFrequencies = [1, 2, 3].map(circularOrder => {
    const [root] = computeBesselJZeros(circularOrder, 1);
    return root / Math.sqrt(surfaceDensity + (2 * AIR_DENSITY * radius) / root);
  });
  const baseline = planeWaveFrequencies
    .slice(1)
    .map(frequency => frequency / planeWaveFrequencies[0]);
  const {frequencies} = createTimpaniModel({radius, surfaceDensity, tension: 3000});
  // (0,2) is the fourth structural mode, between (2,1) and (3,1).
  const baffled = [frequencies[2] / frequencies[1], frequencies[4] / frequencies[1]];
  // A 26-inch timpani measured by Christian et al. (1984), doi:10.1121/1.391449.
  const measured = [1.5, 1.98];
  console.log(
    `Timpani (2,1)/(1,1), (3,1)/(1,1) — plane wave ${baseline.map(ratio => ratio.toFixed(4)).join(', ')}; baffled modes ${baffled.map(ratio => ratio.toFixed(4)).join(', ')}`
  );
  for (let index = 0; index < measured.length; index++) {
    expect(Math.abs(baffled[index] - measured[index])).toBeLessThan(
      Math.abs(baseline[index] - measured[index])
    );
  }
});

test('the bare marimba fundamental decays at its material loss rate', () => {
  const instrument = createMarimbaBar(57, 'wood-rosewood', {
    withResonatorTube: false,
    modeCount: 1
  });
  const {signal} = renderInstrument(instrument, STRIKE, 1.25);
  const expected = computeModalDecayTime(
    instrument.model.dampingRatios[0],
    instrument.model.frequencies[0]
  );
  const measured = measureDecayTime(signal, SAMPLE_RATE);
  const error = measured / expected - 1;
  console.log(
    `Marimba mode 1 T60: ${measured.toFixed(4)} s measured, ${expected.toFixed(4)} s expected (${(100 * error).toFixed(3)}%)`
  );
  expect(Math.abs(error)).toBeLessThan(0.1);
});
