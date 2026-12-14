// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  createCelloString,
  createViolinString
} from '../../src/physical-synthesis/bowed-instruments';
import {computeSchellengForceLimits} from '../../src/physical-synthesis/bowed-string';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency
} from '../../src/physical-synthesis/string-physics';
import {computeMidiNoteFrequency} from '../../src/physical-synthesis/tuning';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {isNumericallyHealthy, measureDecayTime, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const BOW_VELOCITY = 0.2;
const BOW_POSITION = 0.1;

function createStroke(position = BOW_POSITION, pressure?: number, duration = 1.5): ExcitationEvent {
  return {time: 0, kind: 'bow', position, velocity: BOW_VELOCITY, pressure, duration};
}

const pitchCases = [
  ...[55, 62, 69, 76, 83, 88].map(note => ({
    instrument: 'violin',
    create: createViolinString,
    note
  })),
  ...[36, 43, 50, 57, 64].map(note => ({instrument: 'cello', create: createCelloString, note}))
];

test.each(pitchCases)('$instrument MIDI $note sustains its Helmholtz pitch', ({
  instrument,
  create,
  note
}) => {
  const {voice, targetFrequency} = create(note, {body: false});
  const output = renderOffline(voice, [createStroke()], 1.5, SAMPLE_RATE);
  const steady = sliceSeconds(output, SAMPLE_RATE, 0.5, 1);
  const frequency = estimateFundamentalFrequency(steady, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.75,
    maximumFrequency: targetFrequency * 1.4
  });
  const pitchError = convertFrequencyRatioToCents(frequency, targetFrequency);
  const magnitude = estimatePartialFrequency(steady, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  console.log(
    `${instrument} ${note}: pitch error ${pitchError.toFixed(2)} cents; fundamental ${magnitude.toExponential(2)} N`
  );
  expect(magnitude).toBeGreaterThan(0.001);
  expect(Math.abs(pitchError)).toBeLessThan(5);
});

test('alternates stick and slip at the bow once per period', () => {
  const {voice, targetFrequency} = createViolinString('G', {body: false});
  renderOffline(voice, [createStroke()], 1, SAMPLE_RATE);
  const output = new Float32Array(Math.round((20 * SAMPLE_RATE) / targetFrequency));
  let previousStick = voice.isBowSticking;
  let stickSamples = 0;
  let releases = 0;
  let peakSlipSpeed = 0;
  for (let frame = 0; frame < output.length; frame++) {
    voice.renderBlock(output, frame, 1);
    const sticking = voice.isBowSticking;
    if (sticking) {
      stickSamples++;
      expect(voice.bowPointVelocity).toBeCloseTo(BOW_VELOCITY, 6);
    } else {
      releases += Number(previousStick);
      peakSlipSpeed = Math.max(peakSlipSpeed, Math.abs(BOW_VELOCITY - voice.bowPointVelocity));
    }
    previousStick = sticking;
  }
  const stickFraction = stickSamples / output.length;
  console.log(`Stick fraction ${stickFraction.toFixed(3)}; ${releases} releases in 20 periods`);
  expect(Math.abs(stickFraction - (1 - BOW_POSITION))).toBeLessThan(0.1);
  expect(releases).toBeGreaterThanOrEqual(19);
  expect(releases).toBeLessThanOrEqual(21);
  expect(peakSlipSpeed).toBeGreaterThan(BOW_VELOCITY);
});

test('bowing one fifth of the length from the bridge suppresses harmonics 5 and 10', () => {
  const position = 0.2;
  const {voice, targetFrequency} = createViolinString('G', {body: false, bowPosition: position});
  const output = renderOffline(voice, [createStroke(position)], 1.5, SAMPLE_RATE);
  const steady = sliceSeconds(output, SAMPLE_RATE, 0.5, 1);
  const fundamental = estimateFundamentalFrequency(steady, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.75,
    maximumFrequency: targetFrequency * 1.4
  });
  const magnitude = (harmonic: number) =>
    estimatePartialFrequency(steady, SAMPLE_RATE, fundamental * harmonic, {searchCents: 0})
      .magnitude;
  const reference = (magnitude(4) + magnitude(6)) / 2;
  expect(reference).toBeGreaterThan(0.001);
  for (const harmonic of [5, 10]) {
    const relativeDecibels = 20 * Math.log10(magnitude(harmonic) / reference);
    console.log(`Harmonic ${harmonic}: ${relativeDecibels.toFixed(1)} dB relative to 4 and 6`);
    expect(relativeDecibels).toBeLessThanOrEqual(-15);
  }
});

test('Schelleng default force produces a strong period within the predicted limits', () => {
  const {voice, properties, targetFrequency, defaultBowForce} = createViolinString('G', {
    body: false
  });
  const {minimumForce, maximumForce} = computeSchellengForceLimits(
    properties,
    BOW_POSITION,
    BOW_VELOCITY
  );
  expect(defaultBowForce).toBeCloseTo(Math.sqrt(minimumForce * maximumForce), 10);
  expect(defaultBowForce).toBeGreaterThan(minimumForce);
  expect(defaultBowForce).toBeLessThan(maximumForce);

  const measurePeriod = (pressure: number) => {
    voice.reset();
    const audio = renderOffline(voice, [createStroke(BOW_POSITION, pressure)], 1.5, SAMPLE_RATE);
    const steady = sliceSeconds(audio, SAMPLE_RATE, 0.5, 1);
    const frequency = estimateFundamentalFrequency(steady, SAMPLE_RATE, {
      minimumFrequency: targetFrequency * 0.75,
      maximumFrequency: targetFrequency * 1.4
    });
    let mean = 0;
    for (const sample of steady) {
      mean += sample;
    }
    mean /= steady.length;
    const lag = Math.round(SAMPLE_RATE / targetFrequency);
    let covariance = 0;
    let energy = 0;
    let delayedEnergy = 0;
    for (let index = lag; index < steady.length; index++) {
      const sample = steady[index] - mean;
      const delayed = steady[index - lag] - mean;
      covariance += sample * delayed;
      energy += sample ** 2;
      delayedEnergy += delayed ** 2;
    }
    return {
      error: convertFrequencyRatioToCents(frequency, targetFrequency),
      correlation: covariance / Math.sqrt(energy * delayedEnergy + 1e-30),
      amplitude: Math.sqrt(energy / (steady.length - lag))
    };
  };
  const playable = measurePeriod(defaultBowForce);
  const belowLimit = measurePeriod(minimumForce / 8);
  console.log(
    `Schelleng in range: ${JSON.stringify(playable)}; below minimum/4: ${JSON.stringify(belowLimit)}`
  );
  expect(playable.correlation).toBeGreaterThan(0.95);
  expect(playable.amplitude).toBeGreaterThan(0.01);
  expect(Math.abs(playable.error)).toBeLessThan(5);
});

test('open and stopped physical parameters round-trip with either stiffness setting', () => {
  for (const dispersionSectionCount of [0, 2]) {
    const options = {dispersionSectionCount};
    const violin = createViolinString('E', options);
    const stoppedViolin = createViolinString(88, options);
    const cello = createCelloString('A', options);
    const stoppedCello = createCelloString(64, options);
    expect(violin.stoppedLength).toBe(0.328);
    expect(cello.stoppedLength).toBe(0.69);
    expect(stoppedViolin.stringName).toBe('E');
    expect(stoppedCello.stringName).toBe('A');
    expect(stoppedViolin.targetFrequency).toBe(computeMidiNoteFrequency(88));
    expect(stoppedCello.targetFrequency).toBe(computeMidiNoteFrequency(64));
    for (const {voice, properties, stoppedLength, targetFrequency} of [
      violin,
      stoppedViolin,
      cello,
      stoppedCello
    ]) {
      const flexible = computeStringFundamental(
        stoppedLength,
        properties.tension,
        properties.linearDensity
      );
      const physical = computeStringPartialFrequency(
        flexible,
        dispersionSectionCount ? computeStiffStringInharmonicity(properties) : 0,
        1
      );
      expect(properties.length).toBe(stoppedLength);
      expect(Math.abs(voice.firstPartialFrequency / flexible - 1)).toBeLessThan(0.005);
      expect(physical / targetFrequency).toBeCloseTo(1, 10);
      expect(voice.firstPartialFrequency / targetFrequency).toBeCloseTo(1, 10);
    }
  }
});

test('a pluck initializes the displacement profile and rings at the string fundamental', () => {
  const {voice, properties, targetFrequency} = createViolinString('G', {
    body: false,
    profilePointCount: 9
  });
  const force = 0.5;
  const position = 0.3;
  voice.excite({time: 0, kind: 'pluck', position, force});
  const profile = new Float32Array(voice.modeCount);
  voice.getModalAmplitudes(profile);
  expect(profile.indexOf(Math.max(...profile))).toBe(6);
  const height = (force * properties.length * position * (1 - position)) / properties.tension;
  expect(Math.abs(profile[6] / height - 1)).toBeLessThan(0.02);
  const audio = renderOffline(voice, [], 0.6, SAMPLE_RATE);
  const frequency = estimateFundamentalFrequency(audio, SAMPLE_RATE, {
    minimumFrequency: targetFrequency * 0.75,
    maximumFrequency: targetFrequency * 1.4
  });
  const magnitude = estimatePartialFrequency(audio, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  expect(magnitude).toBeGreaterThan(0.01);
  expect(Math.abs(convertFrequencyRatioToCents(frequency, targetFrequency))).toBeLessThan(5);
});

test('renders 30 seconds of bowing and the release without subnormals', () => {
  const {voice} = createCelloString('D', {profilePointCount: 12});
  const start = performance.now();
  const audio = renderOffline(
    voice,
    [
      createStroke(BOW_POSITION, undefined, 30),
      {...createStroke(0.16, undefined, 15), time: 15, velocity: 0.3}
    ],
    35,
    SAMPLE_RATE
  );
  const speed = 35000 / (performance.now() - start);
  const tail = sliceSeconds(audio, SAMPLE_RATE, 34, 1);
  const decay = measureDecayTime(sliceSeconds(audio, SAMPLE_RATE, 30, 4), SAMPLE_RATE);
  console.log(
    `Bowed string render: ${speed.toFixed(1)}× real time; release T60 ${decay.toFixed(2)} s`
  );
  expect(speed).toBeGreaterThan(1);
  expect(isNumericallyHealthy(audio)).toBe(true);
  expect(sliceSeconds(audio, SAMPLE_RATE, 14, 1).some(sample => Math.abs(sample) > 0.01)).toBe(
    true
  );
  expect(sliceSeconds(audio, SAMPLE_RATE, 29, 1).some(sample => Math.abs(sample) > 0.01)).toBe(
    true
  );
  expect(decay).toBeGreaterThan(0);
  expect(tail.every(sample => Math.abs(sample) < 0.001)).toBe(true);
  const profile = new Float32Array(voice.modeCount);
  voice.getModalAmplitudes(profile);
  expect(isNumericallyHealthy(profile)).toBe(true);
  voice.reset();
  voice.getModalAmplitudes(profile);
  expect(profile.every(sample => sample === 0)).toBe(true);
  const prefilled = new Float32Array(16).fill(0.5);
  voice.renderBlock(prefilled, 3, 9);
  expect(prefilled.every(sample => sample === 0.5)).toBe(true);
});
