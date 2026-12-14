// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {SPEED_OF_SOUND_IN_AIR} from '../../src/physical-synthesis/tuning';
import {createFlute} from '../../src/physical-synthesis/wind-instruments';
import {solveFluteBoreLength} from '../../src/physical-synthesis/wind-physics';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {isNumericallyHealthy, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;

function renderFlute(midiNote: number, pressureRatio: number, duration: number, length: number) {
  const {voice, targetFrequency, nominalPressure} = createFlute(midiNote, {
    sampleRate: SAMPLE_RATE
  });
  const signal = renderOffline(
    voice,
    [{time: 0, kind: 'breath', position: 0, pressure: nominalPressure * pressureRatio, duration}],
    length,
    SAMPLE_RATE
  );
  return {voice, signal, targetFrequency, nominalPressure};
}

test.each([
  60, 67, 72, 79, 84, 91, 96
])('flute MIDI %i stays within five cents of equal temperament (factory regression)', midiNote => {
  const {signal, targetFrequency} = renderFlute(midiNote, 1, 1, 1);
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 0.5, 0.5);
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.8,
    maximumFrequency: targetFrequency * 1.2
  });
  const pitchError = convertFrequencyRatioToCents(frequency, targetFrequency);
  const magnitude = estimatePartialFrequency(sustain, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  console.log(`Flute MIDI ${midiNote}: pitch error ${pitchError.toFixed(3)} cents`);
  expect(magnitude).toBeGreaterThan(1e-6);
  expect(Math.abs(pitchError)).toBeLessThan(5);
});

test('the flute radiates both even and odd harmonics', () => {
  const {signal, targetFrequency} = renderFlute(72, 1, 1, 1);
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 0.5, 0.5);
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.8,
    maximumFrequency: targetFrequency * 1.2
  });
  const first = estimatePartialFrequency(sustain, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  const second = estimatePartialFrequency(sustain, SAMPLE_RATE, 2 * frequency, {
    searchCents: 0
  }).magnitude;
  const third = estimatePartialFrequency(sustain, SAMPLE_RATE, 3 * frequency, {
    searchCents: 0
  }).magnitude;
  const secondOverFirst = 20 * Math.log10(second / first);
  console.log(`Flute H2/H1 ${secondOverFirst.toFixed(1)} dB`);
  expect(first).toBeGreaterThan(1e-6);
  expect(secondOverFirst).toBeGreaterThan(-25);
  expect(third).toBeGreaterThan(1e-6);
});

test('the flute factory uses the requested mouth and foot phase (factory regression)', () => {
  const radius = 0.0095;
  for (const embouchureEndCorrection of [undefined, 0.015]) {
    const {targetFrequency, boreLength, jetLength} = createFlute(60, {
      radius,
      embouchureEndCorrection
    });
    const wavenumber = (2 * Math.PI * targetFrequency) / SPEED_OF_SOUND_IN_AIR;
    const footPhase = Math.atan(wavenumber * 0.6133 * radius);
    const mouthPhase = Math.atan(wavenumber * (embouchureEndCorrection ?? 0.6133 * radius));
    expect(wavenumber * boreLength + mouthPhase + footPhase).toBeCloseTo(Math.PI, 12);
    expect(boreLength).toBeCloseTo(
      solveFluteBoreLength(targetFrequency, radius, embouchureEndCorrection),
      12
    );
    expect(jetLength).toBeGreaterThan(0.004);
    expect(jetLength).toBeLessThan(0.009);
  }
});

test('the flute is silent below its minimum jet pressure', () => {
  const {signal} = renderFlute(72, 0.003, 1, 1.5);
  expect(signal.every(sample => sample === 0)).toBe(true);
});

test('raising breath pressure on the same flute bore and jet can excite the octave', () => {
  const {voice, targetFrequency, nominalPressure} = createFlute(60, {sampleRate: SAMPLE_RATE});
  const signal = renderOffline(
    voice,
    [
      {time: 0, kind: 'breath', position: 0, pressure: nominalPressure},
      {time: 1, kind: 'breath', position: 0, pressure: 8 * nominalPressure}
    ],
    3,
    SAMPLE_RATE
  );
  const sustain = sliceSeconds(signal, SAMPLE_RATE, 2.5, 0.5);
  const firstRegister = estimatePartialFrequency(sustain, SAMPLE_RATE, targetFrequency, {
    searchCents: 30
  });
  const octave = estimatePartialFrequency(sustain, SAMPLE_RATE, 2 * targetFrequency, {
    searchCents: 30
  });
  const playedPitch = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 1.6,
    maximumFrequency: targetFrequency * 2.2
  });
  const octaveError = convertFrequencyRatioToCents(octave.frequency, 2 * targetFrequency);
  const octaveOverFundamental = 20 * Math.log10(octave.magnitude / firstRegister.magnitude);
  console.log(
    `Flute overblow: ${octaveError.toFixed(2)} cents, octave/fundamental ${octaveOverFundamental.toFixed(1)} dB`
  );
  expect(octaveOverFundamental).toBeGreaterThan(20);
  expect(Math.abs(octaveError)).toBeLessThan(15);
  expect(Math.abs(convertFrequencyRatioToCents(playedPitch, 2 * targetFrequency))).toBeLessThan(15);
});

test('flute renders a healthy long breath and reset restores the turbulence seed and profile', () => {
  const start = performance.now();
  const {voice, signal, nominalPressure} = renderFlute(72, 1, 30, 31);
  const speed = 31000 / (performance.now() - start);
  console.log(`Flute: ${speed.toFixed(1)}× realtime`);
  expect(speed).toBeGreaterThan(1);
  expect(isNumericallyHealthy(signal)).toBe(true);
  voice.reset();
  const profile = new Float32Array(voice.modeCount);
  voice.getModalAmplitudes(profile);
  expect(profile.every(pressure => pressure === 0)).toBe(true);
  const breath = {
    time: 0,
    kind: 'breath',
    position: 0,
    pressure: nominalPressure,
    duration: 0.1
  } as const;
  expect(renderOffline(voice, [breath], 0.1, SAMPLE_RATE)).toEqual(signal.subarray(0, 4800));
  voice.getModalAmplitudes(profile);
  expect(profile.some(pressure => pressure !== 0)).toBe(true);
});
