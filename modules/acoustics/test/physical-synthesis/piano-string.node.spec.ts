// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {measureRenderSpeed, renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {createPianoNote} from '../../src/physical-synthesis/piano-instruments';
import {PianoString, createSoundboardModel} from '../../src/physical-synthesis/piano-string';
import {
  computeStringFundamental,
  computeStringPartialFrequency
} from '../../src/physical-synthesis/string-physics';
import type {StringPhysicalProperties} from '../../src/physical-synthesis/string-physics';
import {computeMidiNoteFrequency} from '../../src/physical-synthesis/tuning';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';
import {WaveEquationSimulator} from '../../src/wave-simulation/wave-equation-cpu';
import {getStableTimeStep} from '../../src/wave-simulation/wave-mode-frequencies';
import {isNumericallyHealthy, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const STRIKE: ExcitationEvent = {time: 0, kind: 'hammer', position: 0.118, velocity: 3};

function measureFiniteDifferencePartial(
  string: StringPhysicalProperties,
  partial: number,
  intervals: number
): number {
  const {length, tension, linearDensity, youngsModulus, diameter} = string;
  const spatial = {
    dimensions: 1 as const,
    cellCountX: intervals - 1,
    cellCountY: 1,
    cellSize: length / intervals,
    waveSpeed: Math.sqrt(tension / linearDensity)
  };
  const simulation = {
    boundary: 'fixed' as const,
    damping: 0,
    stiffness: (youngsModulus * Math.PI * (diameter / 2) ** 4) / (4 * linearDensity)
  };
  const timeStep = getStableTimeStep(spatial, simulation);
  const current = Float32Array.from({length: spatial.cellCountX}, (_, index) =>
    Math.sin((Math.PI * partial * (index + 1)) / intervals)
  );
  const simulator = new WaveEquationSimulator({
    grid: {...spatial, timeStep},
    simulation,
    initialState: {current, previous: current}
  });
  const probe = Math.round(intervals / (2 * partial)) - 1;
  let previous = simulator.sample(probe, 0);
  let firstCrossing = 0;
  let crossingCount = 0;
  const maximumSteps = Math.ceil((12 * length) / (spatial.waveSpeed * partial * timeStep));
  for (let step = 1; step <= maximumSteps; step++) {
    simulator.step(1);
    const value = simulator.sample(probe, 0);
    if (previous < 0 && value >= 0) {
      const crossing = step - value / (value - previous);
      if (crossingCount === 0) {
        firstCrossing = crossing;
      }
      if (++crossingCount === 5) {
        return 4 / ((crossing - firstCrossing) * timeStep);
      }
    }
    previous = value;
  }
  throw new Error('The finite-difference string did not complete five cycles');
}

// A0 is 1.6e-4 to 1.9e-4 in the two Steinway grands in Galembo & Askenfelt (1994), table 1.
// The Kawai grand measurements in Piano Technicians Journal (June 1993), p. 48,
// give f2/(2f1) = 2^(1.1/1200) at C4 and 2^(19.6/1200) at C7. The corresponding
// B values use B = (ratio² − 1)/(4 − ratio²). These are descriptive comparisons.
test.each([
  [21, '1.6e-4–1.9e-4'],
  [60, '4.24e-4'],
  [96, '7.69e-3']
] as const)('piano MIDI %i partials agree with a finite-difference stiff string', (note, publishedInharmonicity) => {
  // The upper C7 partials exceed the usual 10 kHz rendering cap.
  const sampleRate = 96000;
  const piano = createPianoNote(note, {
    sampleRate,
    stringCount: 1,
    maxPartialFrequency: 0.45 * sampleRate
  });
  const string = piano.strings[0];
  const audio = sliceSeconds(
    renderOffline(piano.voice, [STRIKE], 1.25, sampleRate),
    sampleRate,
    0.025,
    1.2
  );
  const errors: number[] = [];
  const gridDifferences: number[] = [];
  let fineFrequency = 0;
  for (let partial = 1; partial <= 10; partial++) {
    const coarse = measureFiniteDifferencePartial(string, partial, 256);
    fineFrequency = measureFiniteDifferencePartial(string, partial, 512);
    const reference = fineFrequency + (fineFrequency - coarse) / 3;
    const peak = estimatePartialFrequency(audio, sampleRate, reference, {searchCents: 100});
    expect(peak.magnitude).toBeGreaterThan(0);
    gridDifferences.push(Math.abs(convertFrequencyRatioToCents(fineFrequency, reference)));
    errors.push(convertFrequencyRatioToCents(peak.frequency, reference));
  }
  // The highest tested partial is most sensitive to stiffness. Use the same spatial
  // grid for the reference and the two deliberately incorrect bending rigidities.
  const flexible = measureFiniteDifferencePartial({...string, youngsModulus: 0}, 10, 512);
  const tooFlexible = measureFiniteDifferencePartial(
    {...string, youngsModulus: 0.8 * string.youngsModulus},
    10,
    512
  );
  const worstError = Math.max(...errors.map(Math.abs));
  const worstGridDifference = Math.max(...gridDifferences);
  const flexibleGap = Math.abs(convertFrequencyRatioToCents(flexible, fineFrequency));
  const reducedGap = Math.abs(convertFrequencyRatioToCents(tooFlexible, fineFrequency));
  console.log({
    pianoNote: note,
    inharmonicity: piano.inharmonicity,
    publishedInharmonicity,
    worstError,
    errors,
    worstGridDifference,
    flexibleGap,
    reducedGap
  });
  // The grid check bounds the correction even before extrapolation. The two-cent render
  // tolerance excludes the flexible string (~17–416 cents) and a 20% underestimate
  // of bending rigidity (~3–69 cents) across these notes.
  expect(worstGridDifference).toBeLessThan(0.5);
  expect(worstError).toBeLessThan(2);
  expect(flexibleGap).toBeGreaterThan(2);
  expect(reducedGap).toBeGreaterThan(2);
});

test.each([33, 45, 60])('MIDI %i renders the computed partials (renderer regression)', midiNote => {
  const {voice, strings, inharmonicity} = createPianoNote(midiNote, {stringCount: 1});
  const {length, tension, linearDensity} = strings[0];
  const flexibleFundamental = computeStringFundamental(length, tension, linearDensity);
  const audio = sliceSeconds(renderOffline(voice, [STRIKE], 1.2, SAMPLE_RATE), SAMPLE_RATE, 0.2, 1);
  const offsets = [];
  const measuredInharmonicities = [];
  let maximumHarmonicError = 0;
  for (let partial = 1; partial <= 10; partial++) {
    const predicted = computeStringPartialFrequency(flexibleFundamental, inharmonicity, partial);
    const peak = estimatePartialFrequency(audio, SAMPLE_RATE, predicted, {searchCents: 30});
    expect(peak.magnitude).toBeGreaterThan(0);
    const error = Math.abs(convertFrequencyRatioToCents(peak.frequency, predicted));
    expect(error, `partial ${partial}`).toBeLessThan(2);
    offsets.push(error);
    // Higher partials give a more sensitive estimate of stiffness than the fundamental.
    if (partial >= 6) {
      measuredInharmonicities.push(
        ((peak.frequency / (partial * flexibleFundamental)) ** 2 - 1) / partial ** 2
      );
    }
    maximumHarmonicError = Math.max(
      maximumHarmonicError,
      Math.abs(
        convertFrequencyRatioToCents(peak.frequency, partial * computeMidiNoteFrequency(midiNote))
      )
    );
  }
  expect(maximumHarmonicError).toBeGreaterThan(5);
  const measuredInharmonicity =
    measuredInharmonicities.reduce((sum, value) => sum + value, 0) / measuredInharmonicities.length;
  console.log(
    `MIDI ${midiNote}: B=${measuredInharmonicity.toExponential(4)}, maximum error=${Math.max(...offsets).toFixed(3)} cents, harmonic error=${maximumHarmonicError.toFixed(1)} cents`
  );
});

test.each([
  21, 33, 45, 57, 69, 81, 93, 105, 108
])('MIDI %i renders its 12-TET fundamental', midiNote => {
  const {voice} = createPianoNote(midiNote);
  const target = computeMidiNoteFrequency(midiNote);
  const audio = sliceSeconds(
    renderOffline(voice, [STRIKE], 1.5, SAMPLE_RATE),
    SAMPLE_RATE,
    0.2,
    1.3
  );
  const frequency = estimateFundamentalFrequency(audio, SAMPLE_RATE, {
    minimumFrequency: target * 0.8,
    maximumFrequency: target * 1.2
  });
  const error = convertFrequencyRatioToCents(frequency, target);
  const magnitude = estimatePartialFrequency(audio, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  expect(magnitude).toBeGreaterThan(0);
  expect(Math.abs(error)).toBeLessThan(5);
  console.log(`MIDI ${midiNote}: fundamental error=${error.toFixed(3)} cents`);
});

test('the 88-key scale inverts the first-partial equation (factory regression)', () => {
  const curve: string[] = [];
  const checkpoints = [21, 24, 33, 36, 45, 48, 60, 72, 84, 96, 108];
  for (let midiNote = 21; midiNote <= 108; midiNote++) {
    const {strings, targetFrequency, inharmonicity} = createPianoNote(midiNote, {detuneCents: 0});
    const expectedCount = midiNote <= 28 ? 1 : midiNote <= 48 ? 2 : 3;
    expect(strings).toHaveLength(expectedCount);
    expect(targetFrequency).toBe(computeMidiNoteFrequency(midiNote));
    for (const {length, tension, linearDensity} of strings) {
      const flexibleFundamental = computeStringFundamental(length, tension, linearDensity);
      const firstPartial = computeStringPartialFrequency(flexibleFundamental, inharmonicity, 1);
      expect(Math.abs(firstPartial / targetFrequency - 1)).toBeLessThan(1e-9);
    }
    expect(inharmonicity).toBeGreaterThanOrEqual(5e-5);
    expect(inharmonicity).toBeLessThanOrEqual(5e-2);
    if (checkpoints.includes(midiNote)) {
      curve.push(`${midiNote}=${inharmonicity.toExponential(2)}`);
    }
  }
  console.log(`Keyboard stiffness B by MIDI note: ${curve.join(', ')}`);
});

test('a faster hammer has shorter contact and excites a brighter spectrum', () => {
  const midiNote = 21;
  const velocities = [1.5, 3, 6];
  const {strings, inharmonicity, hammer} = createPianoNote(midiNote, {stringCount: 1});
  const {length, tension, linearDensity} = strings[0];
  const flexibleFundamental = computeStringFundamental(length, tension, linearDensity);
  const firstPartial = computeStringPartialFrequency(flexibleFundamental, inharmonicity, 1);
  const eighthPartial = computeStringPartialFrequency(flexibleFundamental, inharmonicity, 8);
  const results = velocities.map(velocity => {
    const {voice} = createPianoNote(midiNote, {stringCount: 1});
    const audio = renderOffline(voice, [{...STRIKE, velocity}], 0.7, SAMPLE_RATE);
    const steadyAudio = sliceSeconds(audio, SAMPLE_RATE, 0.1, 0.6);
    const brightness =
      estimatePartialFrequency(steadyAudio, SAMPLE_RATE, eighthPartial, {searchCents: 0})
        .magnitude /
      estimatePartialFrequency(steadyAudio, SAMPLE_RATE, firstPartial, {searchCents: 0}).magnitude;
    return {duration: voice.lastContactDuration, brightness};
  });
  console.log(
    `Hammer at ${velocities.join('/')} m/s: contact ${results.map(({duration}) => (1000 * duration).toFixed(2)).join('/')} ms, partial 8:1 ${results.map(({brightness}) => brightness.toFixed(3)).join('/')}`
  );
  const power = -(hammer.exponent - 1) / (hammer.exponent + 1);
  expect(results[0].duration).toBeGreaterThan(0);
  for (let index = 1; index < results.length; index++) {
    const previous = results[index - 1];
    const current = results[index];
    const predictedRatio = (velocities[index] / velocities[0]) ** power;
    expect(current.duration).toBeGreaterThan(0);
    expect(current.duration).toBeLessThan(previous.duration);
    expect(Math.abs(current.duration / results[0].duration / predictedRatio - 1)).toBeLessThan(0.2);
    expect(current.brightness).toBeGreaterThan(previous.brightness);
  }
});

test.each([
  [21, 4],
  [108, 1]
])('MIDI %i rigid-target contact calibration gives %i ms (factory regression)', (midiNote, milliseconds) => {
  const {voice, hammer, strings} = createPianoNote(midiNote);
  const samplePeriod = 1 / 192000;
  let velocity = 3;
  let compression = velocity * samplePeriod;
  for (let elapsedFrames = 1; elapsedFrames < 1920; elapsedFrames++) {
    const force = strings.length * hammer.stiffness * compression ** hammer.exponent;
    velocity -= (force / hammer.mass) * samplePeriod;
    compression += velocity * samplePeriod;
    if (compression <= 0) {
      const rigidContactMilliseconds = elapsedFrames * samplePeriod * 1000;
      expect(Math.abs(rigidContactMilliseconds - milliseconds)).toBeLessThan(0.03);
      renderOffline(voice, [STRIKE], 0.08, SAMPLE_RATE);
      // Askenfelt & Jansson (1990), figure 7, measured roughly 4 ms in the bass
      // and under 1 ms in the highest treble against vibrating piano strings.
      console.log({
        midiNote,
        rigidContactMilliseconds,
        renderedContactMilliseconds: 1000 * voice.lastContactDuration,
        publishedContact: midiNote === 21 ? 'about 4 ms' : 'under 1 ms'
      });
      return;
    }
  }
  throw new Error('Hammer did not rebound from the rigid target');
});

test('detuned unison loses fundamental energy faster during the attack', () => {
  const {voice, targetFrequency} = createPianoNote(60, {stringCount: 3, detuneCents: 0.7});
  const output = renderOffline(voice, [STRIKE], 4, SAMPLE_RATE);
  const uncoupled = createPianoNote(60, {stringCount: 3, detuneCents: 0.7, bridgeConductance: 0});
  const uncoupledOutput = renderOffline(uncoupled.voice, [STRIKE], 0.5, SAMPLE_RATE);
  const early = measureFundamentalDecay(output, targetFrequency, 0, 0.5);
  const late = measureFundamentalDecay(output, targetFrequency, 2, 4);
  const uncoupledEarly = measureFundamentalDecay(uncoupledOutput, targetFrequency, 0, 0.5);
  expect(early).toBeGreaterThan(late);
  expect(late).toBeGreaterThan(0);
  expect(early).toBeGreaterThan(uncoupledEarly);
  console.log(
    `Fundamental decay: ${early.toFixed(2)} dB/s early, ${late.toFixed(2)} dB/s late, ${uncoupledEarly.toFixed(2)} dB/s early with zero conductance`
  );
});

test('a hammer at one eighth of the string suppresses partial eight', () => {
  const {voice, strings, inharmonicity} = createPianoNote(45, {
    stringCount: 1,
    strikeFraction: 1 / 8
  });
  const {length, tension, linearDensity} = strings[0];
  const flexibleFundamental = computeStringFundamental(length, tension, linearDensity);
  const audio = sliceSeconds(renderOffline(voice, [STRIKE], 1.2, SAMPLE_RATE), SAMPLE_RATE, 0.2, 1);
  const magnitudes = [7, 8, 9].map(
    partial =>
      estimatePartialFrequency(
        audio,
        SAMPLE_RATE,
        computeStringPartialFrequency(flexibleFundamental, inharmonicity, partial),
        {searchCents: 0}
      ).magnitude
  );
  const suppression = 20 * Math.log10(Math.min(magnitudes[0], magnitudes[2]) / magnitudes[1]);
  expect(suppression).toBeGreaterThanOrEqual(20);
  console.log(`Strike-position notch: ${suppression.toFixed(1)} dB below the weaker neighbor`);
});

test('the modal stream contains string-major displacements followed by soundboard displacements', () => {
  const board = createSoundboardModel({modeCount: 4});
  expect(board.frequencies[0]).toBeGreaterThan(0);
  expect(board.radiationWeights[0]).toBeGreaterThan(0);
  expect(board.radiationWeights[1]).toBe(0);
  const {strings, hammer} = createPianoNote(60, {stringCount: 2, detuneCents: 0});
  const voice = new PianoString(strings, {
    sampleRate: SAMPLE_RATE,
    maxPartialCount: 3,
    soundboard: board,
    hammer
  });
  expect(voice.getStringModeLayout()).toEqual({
    stringCount: 2,
    partialsPerString: [3, 3],
    soundboardModeCount: 4
  });
  const modal = new Float32Array(voice.modeCount);
  const buffer = new Float32Array(256).fill(0.25);
  voice.renderBlock(buffer, 0, buffer.length);
  expect(buffer.every(value => value === 0.25)).toBe(true);
  voice.excite({time: 0, kind: 'strike', position: 1 / 9});
  voice.renderBlock(buffer, 4, 248);
  expect(buffer[0]).toBe(0.25);
  expect(buffer[255]).toBe(0.25);
  expect(buffer.subarray(4, 252).some(value => value !== 0.25)).toBe(true);
  voice.getModalAmplitudes(modal);
  expect(modal.subarray(0, 3)).toEqual(modal.subarray(3, 6));
  expect(modal.subarray(0, 3).some(value => value !== 0)).toBe(true);
  expect(modal.subarray(6).some(value => value !== 0)).toBe(true);
  voice.reset();
  voice.getModalAmplitudes(modal);
  expect(modal).toEqual(new Float32Array(voice.modeCount));
  expect(voice.lastContactDuration).toBe(0);
});

test('filters partials by detuned frequency and rejects unstable bridge feedback', () => {
  const {strings, hammer, targetFrequency} = createPianoNote(60, {stringCount: 2});
  const voice = new PianoString(strings, {
    sampleRate: SAMPLE_RATE,
    maxPartialFrequency: targetFrequency,
    detuneCents: [-1, 1],
    soundboard: false,
    hammer
  });
  expect(voice.getStringModeLayout()).toEqual({
    stringCount: 2,
    partialsPerString: [1, 0],
    soundboardModeCount: 0
  });
  const treble = createPianoNote(108, {sampleRate: 12000, soundboard: false});
  expect(treble.voice.getStringModeLayout().partialsPerString).toEqual([1, 1, 1]);
  expect(() => createPianoNote(60, {bridgeConductance: 1000})).toThrow(
    'stable explicit feedback limit'
  );
});

test.each([21, 108])('MIDI %i stays finite and avoids subnormal tails over 30 s', midiNote => {
  const {voice} = createPianoNote(midiNote);
  const audio = renderOffline(voice, [STRIKE], 30, SAMPLE_RATE);
  expect(isNumericallyHealthy(audio)).toBe(true);
  const modal = new Float32Array(voice.modeCount);
  voice.getModalAmplitudes(modal);
  expect(isNumericallyHealthy(modal)).toBe(true);
});

test.each([21, 60, 96])('MIDI %i renders faster than real time', midiNote => {
  const {voice} = createPianoNote(midiNote);
  const speed = measureRenderSpeed(voice, [STRIKE], 2, SAMPLE_RATE);
  console.log(`MIDI ${midiNote}: piano render speed ${speed.toFixed(1)}× real time`);
  expect(speed).toBeGreaterThan(1);
});

function measureFundamentalDecay(
  output: Float32Array,
  frequency: number,
  start: number,
  end: number
): number {
  const window = 0.1;
  const windowCount = Math.round((end - start) / window);
  let timeVariance = 0;
  let levelCovariance = 0;
  for (let index = 0; index < windowCount; index++) {
    const audio = sliceSeconds(output, SAMPLE_RATE, start + index * window, window);
    const magnitude = estimatePartialFrequency(audio, SAMPLE_RATE, frequency, {
      searchCents: 0
    }).magnitude;
    const centeredTime = (index - (windowCount - 1) / 2) * window;
    timeVariance += centeredTime ** 2;
    levelCovariance += centeredTime * 20 * Math.log10(magnitude);
  }
  return -levelCovariance / timeVariance;
}
