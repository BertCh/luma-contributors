// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {computeMidiNoteFrequency, SPEED_OF_SOUND_IN_AIR} from '../../src/physical-synthesis/tuning';
import {createClarinet} from '../../src/physical-synthesis/wind-instruments';
import {
  BreathEnvelope,
  OpenEndReflection,
  solveClarinetBoreLength
} from '../../src/physical-synthesis/wind-physics';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {isNumericallyHealthy, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;

function renderClarinet(midiNote: number, pressureRatio: number, duration: number, length: number) {
  const {voice, targetFrequency, thresholdPressure} = createClarinet(midiNote, {
    sampleRate: SAMPLE_RATE
  });
  const signal = renderOffline(
    voice,
    [{time: 0, kind: 'breath', position: 0, pressure: thresholdPressure * pressureRatio, duration}],
    length,
    SAMPLE_RATE
  );
  return {voice, signal, targetFrequency, thresholdPressure};
}

function measureRms(signal: Float32Array, start: number, duration: number): number {
  const slice = sliceSeconds(signal, SAMPLE_RATE, start, duration);
  let energy = 0;
  for (const sample of slice) {
    energy += sample ** 2;
  }
  return Math.sqrt(energy / slice.length);
}

test.each([
  50, 55, 60, 65, 70, 75, 80, 84
])('clarinet MIDI %i stays within five cents of equal temperament (factory regression)', midiNote => {
  const {signal, targetFrequency} = renderClarinet(midiNote, 1.5, 1, 1);
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 0.5, 0.5);
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.8,
    maximumFrequency: targetFrequency * 1.2
  });
  const pitchError = convertFrequencyRatioToCents(frequency, targetFrequency);
  const magnitude = estimatePartialFrequency(sustain, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  console.log(`Clarinet MIDI ${midiNote}: pitch error ${pitchError.toFixed(3)} cents`);
  expect(magnitude).toBeGreaterThan(1e-6);
  expect(Math.abs(pitchError)).toBeLessThan(5);
});

test('the default breath plays MIDI 84 within five cents at 96 kHz', () => {
  const sampleRate = 96000;
  const {voice, targetFrequency} = createClarinet(84, {sampleRate});
  const audio = renderOffline(voice, [{time: 0, kind: 'breath', position: 0}], 1.25, sampleRate);
  const played = estimateFundamentalFrequency(audio.subarray(sampleRate / 2), sampleRate, {
    minimumFrequency: 0.8 * targetFrequency,
    maximumFrequency: 1.2 * targetFrequency
  });
  const error = convertFrequencyRatioToCents(played, targetFrequency);
  console.log({clarinetHighNote96kHzCents: error});
  // Playback regression at the upper end of the factory's documented MIDI range.
  expect(Math.abs(error)).toBeLessThan(5);
});

test('the clarinet radiates predominantly odd harmonics at moderate pressure', () => {
  const {signal, targetFrequency} = renderClarinet(60, 1.5, 1, 1);
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 0.5, 0.5);
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.8,
    maximumFrequency: targetFrequency * 1.2
  });
  const [first, second, third, fourth, fifth, sixth, seventh] = Array.from(
    {length: 7},
    (_, index) =>
      estimatePartialFrequency(sustain, SAMPLE_RATE, (index + 1) * frequency, {searchCents: 0})
        .magnitude
  );
  const oddOverEven =
    10 *
    Math.log10(
      (first ** 2 + third ** 2 + fifth ** 2 + seventh ** 2) /
        (second ** 2 + fourth ** 2 + sixth ** 2)
    );
  const secondOverFirst = 20 * Math.log10(second / first);
  const secondOverThird = 20 * Math.log10(second / third);
  console.log(
    `Clarinet odd/even ${oddOverEven.toFixed(1)} dB, H2/H1 ${secondOverFirst.toFixed(1)} dB, H2/H3 ${secondOverThird.toFixed(1)} dB`
  );
  expect(oddOverEven).toBeGreaterThanOrEqual(10);
  expect(secondOverFirst).toBeLessThanOrEqual(-10);
  expect(secondOverThird).toBeLessThanOrEqual(-10);
});

test('the estimated threshold separates decay from sustained oscillation and breath releases', () => {
  const quiet = renderClarinet(60, 0.7, 2, 2);
  const loud = renderClarinet(60, 1.5, 2, 2.75);
  const sustain = measureRms(loud.signal, 1.5, 0.5);
  const belowRatio = measureRms(quiet.signal, 1.5, 0.5) / sustain;
  const sustainRatio = sustain / measureRms(loud.signal, 0.5, 0.5);
  const releaseRatio = measureRms(loud.signal, 2.5, 0.25) / sustain;
  console.log(
    `Clarinet threshold ${loud.thresholdPressure.toFixed(1)} Pa, below/sustain ${belowRatio.toExponential(2)}, late/early sustain ${sustainRatio.toFixed(3)}, release/sustain ${releaseRatio.toExponential(2)}`
  );
  expect(loud.thresholdPressure).toBeGreaterThan(1500);
  expect(loud.thresholdPressure).toBeLessThan(3000);
  expect(belowRatio).toBeLessThan(0.01);
  expect(sustainRatio).toBeGreaterThan(0.5);
  expect(releaseRatio).toBeLessThan(1e-3);
});

test('the clarinet factory uses the closed–open boundary phase (factory regression)', () => {
  const radius = 0.0075;
  const frequency = computeMidiNoteFrequency(60);
  const wavenumber = (2 * Math.PI * frequency) / SPEED_OF_SOUND_IN_AIR;
  const expected = (Math.PI / 2 - Math.atan(wavenumber * 0.6133 * radius)) / wavenumber;
  expect(solveClarinetBoreLength(frequency, radius)).toBeCloseTo(expected, 12);
  expect(createClarinet(60, {radius}).boreLength).toBeCloseTo(expected, 12);
});

test('the inverting open-end filter preserves its magnitude fit (filter regression)', () => {
  const radius = 0.0075;
  const wallTravelLength = 0.6;
  const frequency = 261.63;
  const radiationFrequency = SPEED_OF_SOUND_IN_AIR / (2 * Math.PI * radius);
  const reflection = new OpenEndReflection(frequency, SAMPLE_RATE, radius, wallTravelLength);
  const angularFrequency = (2 * Math.PI * radiationFrequency) / SAMPLE_RATE;
  let sum = 0;
  let real = 0;
  let imaginary = 0;
  for (let frame = 0; frame < 512; frame++) {
    const sample = reflection.process(frame === 0 ? 1 : 0);
    sum += sample;
    real -= sample * Math.cos(angularFrequency * frame);
    imaginary += sample * Math.sin(angularFrequency * frame);
  }
  const wallScale = (3e-5 * wallTravelLength) / radius;
  expect(sum).toBeCloseTo(-Math.exp(-wallScale * Math.sqrt(frequency)), 12);
  expect(Math.hypot(real, imaginary)).toBeCloseTo(
    Math.exp(-0.5 - wallScale * Math.sqrt(radiationFrequency)),
    12
  );
  expect(-Math.atan2(imaginary, real) / angularFrequency).toBeCloseTo(
    reflection.computePhaseDelay(radiationFrequency, SAMPLE_RATE),
    12
  );
});

test('breath pressure follows sample-counted attack, release and explicit zero-pressure events', () => {
  const breath = new BreathEnvelope(1000);
  breath.excite({kind: 'breath', pressure: 1000, duration: 0.02});
  let pressure = 0;
  for (let frame = 0; frame < 20; frame++) {
    pressure = breath.process();
  }
  expect(pressure).toBeCloseTo(1000 * (1 - Math.exp(-1)), 9);
  const attackPressure = pressure;
  breath.excite({kind: 'pluck', pressure: 2000, duration: 10});
  for (let frame = 0; frame < 60; frame++) {
    pressure = breath.process();
  }
  expect(pressure).toBeCloseTo(attackPressure * Math.exp(-1), 9);
  breath.excite({kind: 'breath', pressure: 2000});
  const newPressure = breath.process();
  expect(newPressure).toBeGreaterThan(pressure);
  breath.excite({kind: 'breath', pressure: 0, duration: 10});
  expect(breath.process()).toBeCloseTo(newPressure * Math.exp(-1 / 60), 9);
  breath.reset();
  expect(breath.process()).toBe(0);
});

test('clarinet renders a healthy long breath and exposes a resettable bore pressure profile', () => {
  const start = performance.now();
  const {voice, signal} = renderClarinet(55, 1.5, 30, 31);
  const speed = 31000 / (performance.now() - start);
  console.log(`Clarinet: ${speed.toFixed(1)}× realtime`);
  expect(speed).toBeGreaterThan(1);
  expect(isNumericallyHealthy(signal)).toBe(true);
  voice.excite({
    time: 0,
    kind: 'breath',
    position: 0,
    pressure: voice.computeThresholdPressure() * 1.5
  });
  const output = new Float32Array(24000).fill(1);
  voice.renderBlock(output, 10, output.length - 20);
  expect(output[0]).toBe(1);
  expect(output[output.length - 1]).toBe(1);
  expect(output.some(sample => sample !== 1)).toBe(true);
  const profile = new Float32Array(voice.modeCount);
  voice.getModalAmplitudes(profile);
  expect(profile.some(pressure => pressure !== 0)).toBe(true);
  voice.reset();
  voice.getModalAmplitudes(profile);
  expect(profile.every(pressure => pressure === 0)).toBe(true);
  expect(renderOffline(voice, [], 0.01, SAMPLE_RATE).every(sample => sample === 0)).toBe(true);
});
