// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {InstrumentVoice} from '../../src/physical-synthesis/instrument-voice';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {createHarpString} from '../../src/physical-synthesis/string-instruments';
import {
  computePartialDecayTime,
  computeStringFundamental,
  solveStringTension,
  type StringPhysicalProperties
} from '../../src/physical-synthesis/string-physics';
import {computeMidiNoteFrequency} from '../../src/physical-synthesis/tuning';
import {
  computeLoopDelayCompensation,
  DelayLine,
  designLossFilter,
  designThiranAllpass,
  ThiranAllpass
} from '../../src/physical-synthesis/waveguide-components';
import {
  ExtendedKarplusStrong,
  WaveguideString
} from '../../src/physical-synthesis/waveguide-string';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {isNumericallyHealthy, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const PLUCK = {time: 0, kind: 'pluck', position: 0.21, force: 1} as const;

function createPhysicalString(frequency = 220): StringPhysicalProperties {
  const length = 0.65;
  const linearDensity = 0.001;
  return {
    length,
    linearDensity,
    tension: solveStringTension(frequency, length, linearDensity),
    diameter: 0.0005,
    youngsModulus: 0,
    frequencyIndependentDecayRate: 4,
    frequencyDependentDecayCoefficient: 1e-7
  };
}

function measurePitch(voice: InstrumentVoice, targetFrequency: number, label: string): number {
  const audio = renderOffline(voice, [PLUCK], 1, SAMPLE_RATE);
  const signal = sliceSeconds(audio, SAMPLE_RATE, 0.04, 0.85);
  const frequency = estimateFundamentalFrequency(signal, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.8,
    maximumFrequency: targetFrequency * 1.2
  });
  const pitchError = convertFrequencyRatioToCents(frequency, targetFrequency);
  console.log(`${label}: pitch error ${pitchError.toFixed(3)} cents`);
  expect(Math.abs(pitchError)).toBeLessThan(5);
  return frequency;
}

test('delay taps follow recent writes and wrap, including interpolated profile taps', () => {
  const line = new DelayLine(3);
  expect(line.capacity).toBe(4);
  for (const value of [1, 2, 3, 4, 5]) {
    line.write(value);
  }
  expect(line.read(0)).toBe(5);
  expect(line.read(3)).toBe(2);
  expect(line.readInterpolated(1.5)).toBe(3.5);
  expect(line.getSample(2)).toBe(3);
  line.clear();
  expect(line.read(0)).toBe(0);
});

test('Thiran phase and two-point loss match the implemented transfer functions', () => {
  const delay = 0.8;
  const frequency = 3100;
  const angularFrequency = (2 * Math.PI * frequency) / SAMPLE_RATE;
  expect(designThiranAllpass(delay, 1)[1]).toBeCloseTo((1 - delay) / (1 + delay), 12);
  for (const order of [1, 2, 3, 4]) {
    const allpass = new ThiranAllpass(order - 0.2, order);
    expect(allpass.computePhaseDelay(0, SAMPLE_RATE)).toBeCloseTo(order - 0.2, 11);
    let real = 0;
    let imaginary = 0;
    for (let frame = 0; frame < 100; frame++) {
      const value = allpass.process(frame === 0 ? 1 : 0);
      real += value * Math.cos(angularFrequency * frame);
      imaginary -= value * Math.sin(angularFrequency * frame);
    }
    expect(Math.hypot(real, imaginary)).toBeCloseTo(1, 10);
    expect(Math.atan2(-imaginary, real) / angularFrequency).toBeCloseTo(
      allpass.computePhaseDelay(frequency, SAMPLE_RATE),
      10
    );
  }

  const fundamental = 220;
  const upperFrequency = 4000;
  const loss = designLossFilter(fundamental, SAMPLE_RATE, 3, 15, upperFrequency);
  for (const [frequency, rate] of [
    [fundamental, 3],
    [upperFrequency, 15]
  ]) {
    loss.clear();
    const response = new Float32Array(4096);
    // A steady sinusoid verifies the gain of the sample path, independent of its design formula.
    const normalize = new Float32Array(response.length);
    for (let frame = 0; frame < response.length; frame++) {
      normalize[frame] = Math.sin((2 * Math.PI * frequency * frame) / SAMPLE_RATE);
      response[frame] = loss.process(normalize[frame]);
    }
    const measuredGain =
      estimatePartialFrequency(response, SAMPLE_RATE, frequency, {searchCents: 0}).magnitude /
      estimatePartialFrequency(normalize, SAMPLE_RATE, frequency, {searchCents: 0}).magnitude;
    expect(measuredGain).toBeCloseTo(Math.exp(-rate / fundamental), 5);
  }

  const compensation = computeLoopDelayCompensation(frequency, SAMPLE_RATE, [0.43, 0.27]);
  expect(
    compensation.integerDelay + compensation.tuner.computePhaseDelay(frequency, SAMPLE_RATE) + 0.7
  ).toBeCloseTo(SAMPLE_RATE / frequency, 10);
  const invertedLoop = computeLoopDelayCompensation(frequency, SAMPLE_RATE, 0.7, 3, 0.5);
  expect(
    invertedLoop.integerDelay + invertedLoop.tuner.computePhaseDelay(frequency, SAMPLE_RATE) + 0.7
  ).toBeCloseTo(SAMPLE_RATE / (2 * frequency), 10);
});

test('harp and physical strings render their fundamentals within five cents', () => {
  for (const midiNote of [36, 48, 60, 72, 84, 96]) {
    const {voice, properties, targetFrequency} = createHarpString(midiNote, {
      sampleRate: SAMPLE_RATE
    });
    expect(targetFrequency).toBeCloseTo(computeMidiNoteFrequency(midiNote), 10);
    const ideal = computeStringFundamental(
      properties.length,
      properties.tension,
      properties.linearDensity
    );
    const measured = measurePitch(voice, targetFrequency, `harp MIDI ${midiNote}`);
    expect(Math.abs(measured / ideal - 1)).toBeLessThan(0.005);
  }
  for (const parameters of [
    {length: 0.9, tension: 56, linearDensity: 0.0012},
    {length: 0.42, tension: 67, linearDensity: 0.00055},
    {length: 0.15, tension: 100, linearDensity: 0.0004}
  ]) {
    const {voice, targetFrequency} = createHarpString(
      {...parameters, youngsModulus: 0},
      {sampleRate: SAMPLE_RATE}
    );
    const ideal = computeStringFundamental(
      parameters.length,
      parameters.tension,
      parameters.linearDensity
    );
    const measured = measurePitch(voice, targetFrequency, `physical ${ideal.toFixed(1)} Hz`);
    expect(Math.abs(measured / ideal - 1)).toBeLessThan(0.005);
  }
});

test('omitting loop-filter phase compensation detunes a short high-note loop', () => {
  const targetFrequency = computeMidiNoteFrequency(96);
  const properties = createPhysicalString(targetFrequency);
  const voice = new WaveguideString(properties, {sampleRate: SAMPLE_RATE});
  const highFrequency = 4000;
  const loss = designLossFilter(
    targetFrequency,
    SAMPLE_RATE,
    properties.frequencyIndependentDecayRate +
      properties.frequencyDependentDecayCoefficient * targetFrequency ** 2,
    properties.frequencyIndependentDecayRate +
      properties.frequencyDependentDecayCoefficient * highFrequency ** 2,
    highFrequency
  );
  const compensation = computeLoopDelayCompensation(
    targetFrequency,
    SAMPLE_RATE,
    loss.computePhaseDelay(targetFrequency, SAMPLE_RATE)
  );
  const uncompensatedIntegerDelay = Math.round(SAMPLE_RATE / targetFrequency);
  let low = targetFrequency * 0.8;
  let high = targetFrequency * 1.2;
  for (let iteration = 0; iteration < 40; iteration++) {
    const frequency = (low + high) / 2;
    const delay =
      uncompensatedIntegerDelay +
      loss.computePhaseDelay(frequency, SAMPLE_RATE) +
      compensation.tuner.computePhaseDelay(frequency, SAMPLE_RATE);
    if (frequency * delay < SAMPLE_RATE) {
      low = frequency;
    } else {
      high = frequency;
    }
  }
  const error = convertFrequencyRatioToCents((low + high) / 2, targetFrequency);
  console.log(`uncompensated MIDI 96: ${error.toFixed(2)} cents`);
  expect(Math.abs(error)).toBeGreaterThan(5);
  measurePitch(voice, targetFrequency, 'compensated MIDI 96');
});

test.each([
  220, 300
])('stiff string at %i Hz tracks the continuum partials throughout its fit band', fundamental => {
  const inharmonicity = 0.001;
  const properties = createPhysicalString(fundamental);
  properties.youngsModulus =
    (inharmonicity * 64 * properties.tension * properties.length ** 2) /
    (Math.PI ** 3 * properties.diameter ** 4);
  const voice = new WaveguideString(properties, {sampleRate: SAMPLE_RATE});
  const audio = renderOffline(voice, [{...PLUCK, position: 0.217}], 1.25, SAMPLE_RATE);
  const signal = sliceSeconds(audio, SAMPLE_RATE, 0.03, 1.15);
  const errors: number[] = [];
  for (let partial = 1; ; partial++) {
    // Fletcher's pinned stiff-string continuum law is independent of the delay/allpass model.
    const expected = partial * fundamental * Math.sqrt(1 + inharmonicity * partial ** 2);
    if (expected >= 5000 || inharmonicity * partial ** 2 >= 0.25) {
      break;
    }
    const peak = estimatePartialFrequency(signal, SAMPLE_RATE, expected, {searchCents: 80});
    expect(peak.magnitude).toBeGreaterThan(0);
    errors.push(convertFrequencyRatioToCents(peak.frequency, expected));
  }
  console.log(
    `stiff string at ${fundamental} Hz, band errors (cents): ${errors.map(error => error.toFixed(3)).join(', ')}`
  );
  expect(errors).toHaveLength(15);
  // Five cents rules out the eight-partial fit even though it agrees near the fundamental.
  expect(Math.max(...errors.map(Math.abs))).toBeLessThan(5);
});

test('fundamental T60 follows the string damping rate', () => {
  const fundamental = 220;
  const properties = createPhysicalString(fundamental);
  const voice = new WaveguideString(properties, {sampleRate: SAMPLE_RATE});
  const audio = renderOffline(voice, [PLUCK], 2.2, SAMPLE_RATE);
  let weightedLevels = 0;
  let squaredTimes = 0;
  for (let window = 0; window < 7; window++) {
    const signal = sliceSeconds(audio, SAMPLE_RATE, 0.15 + window * 0.25, 0.25);
    const magnitude = estimatePartialFrequency(signal, SAMPLE_RATE, fundamental, {
      searchCents: 0
    }).magnitude;
    const centeredTime = (window - 3) * 0.25;
    weightedLevels += centeredTime * 20 * Math.log10(magnitude);
    squaredTimes += centeredTime ** 2;
  }
  const measured = (-60 * squaredTimes) / weightedLevels;
  const expected = computePartialDecayTime(properties, fundamental);
  const relativeError = Math.abs(measured / expected - 1);
  console.log(
    `fundamental T60: ${measured.toFixed(4)} s vs ${expected.toFixed(4)} s (${(100 * relativeError).toFixed(3)}%)`
  );
  expect(relativeError).toBeLessThan(0.1);
});

test('plucks produce harmonic nulls at the corresponding string nodes', () => {
  for (const fundamental of [220, 523, 1046]) {
    const voice = new WaveguideString(createPhysicalString(fundamental), {sampleRate: SAMPLE_RATE});
    for (const partial of [2, 3]) {
      voice.reset();
      const audio = renderOffline(voice, [{...PLUCK, position: 1 / partial}], 1, SAMPLE_RATE);
      const signal = sliceSeconds(audio, SAMPLE_RATE, 0.04, 0.85);
      const fundamentalMagnitude = estimatePartialFrequency(signal, SAMPLE_RATE, fundamental, {
        searchCents: 0
      }).magnitude;
      const magnitude = estimatePartialFrequency(signal, SAMPLE_RATE, partial * fundamental, {
        searchCents: 0
      }).magnitude;
      const decibels = 20 * Math.log10(magnitude / fundamentalMagnitude);
      console.log(
        `${fundamental} Hz harmonic ${partial} at position 1/${partial}: ${decibels.toFixed(1)} dB`
      );
      expect(decibels).toBeLessThan(-30);
    }
  }
});

test('extended Karplus–Strong is tuned and deterministic after reset', () => {
  for (const midiNote of [40, 60, 80]) {
    const targetFrequency = computeMidiNoteFrequency(midiNote);
    const voice = new ExtendedKarplusStrong(createPhysicalString(targetFrequency), {
      sampleRate: SAMPLE_RATE
    });
    measurePitch(voice, targetFrequency, `EKS MIDI ${midiNote}`);
    voice.reset();
    const first = renderOffline(voice, [PLUCK], 0.04, SAMPLE_RATE);
    voice.reset();
    expect(renderOffline(voice, [PLUCK], 0.04, SAMPLE_RATE)).toEqual(first);
  }
});

test('waveguide reports displacement with fixed endpoints and both voices sustain healthy realtime rendering', () => {
  const properties = createPhysicalString();
  const waveguide = new WaveguideString(properties, {
    sampleRate: SAMPLE_RATE,
    profilePointCount: 31
  });
  waveguide.excite({...PLUCK, position: 0.5});
  const profile = new Float32Array(waveguide.modeCount);
  waveguide.getModalAmplitudes(profile);
  expect(profile[15]).toBeGreaterThan(0);
  expect(profile.indexOf(Math.max(...profile))).toBe(15);
  expect(waveguide.getDisplacement(0)).toBe(0);
  expect(waveguide.getDisplacement(1)).toBe(0);
  waveguide.reset();
  waveguide.excite({time: 0, kind: 'strike', position: 0.3, velocity: 0.4});
  waveguide.getModalAmplitudes(profile);
  expect(Math.max(...profile.map(Math.abs))).toBeLessThan(1e-8);
  expect(renderOffline(waveguide, [], 0.04, SAMPLE_RATE).some(sample => sample !== 0)).toBe(true);
  for (const voice of [
    waveguide,
    new ExtendedKarplusStrong(properties, {sampleRate: SAMPLE_RATE})
  ]) {
    voice.reset();
    const start = performance.now();
    const audio = renderOffline(voice, [PLUCK], 30, SAMPLE_RATE);
    const speed = 30000 / (performance.now() - start);
    console.log(`${voice.constructor.name}: ${speed.toFixed(1)}× realtime`);
    expect(speed).toBeGreaterThan(1);
    expect(isNumericallyHealthy(audio)).toBe(true);
    expect(audio.some(sample => sample !== 0)).toBe(true);
    voice.reset();
    expect(renderOffline(voice, [], 0.01, SAMPLE_RATE).every(sample => sample === 0)).toBe(true);
  }
});
