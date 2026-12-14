// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {
  INSTRUMENT_KINDS,
  type InstrumentDescriptor,
  createInstrumentVoice
} from '../../src/physical-synthesis/instrument-descriptor';
import {measureRenderSpeed, renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {isNumericallyHealthy} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const AVAILABLE_KINDS = INSTRUMENT_KINDS;
const INSTRUMENTS: {
  [Kind in (typeof AVAILABLE_KINDS)[number]]: {
    descriptor: Extract<InstrumentDescriptor, {instrument: Kind}>;
    event: ExcitationEvent;
  };
} = {
  'marimba-bar': {
    descriptor: {instrument: 'marimba-bar', note: 60, material: 'wood-rosewood'},
    event: {time: 0, kind: 'strike', position: 0.32, velocity: 1}
  },
  'tubular-bell': {
    descriptor: {instrument: 'tubular-bell', note: 69},
    event: {time: 0, kind: 'strike', position: 0.09, velocity: 1}
  },
  timpani: {
    descriptor: {instrument: 'timpani', note: 45},
    event: {time: 0, kind: 'strike', position: 0.6, velocity: 1}
  },
  'harp-string': {
    descriptor: {instrument: 'harp-string', note: 60, profilePointCount: 16},
    event: {time: 0, kind: 'pluck', position: 0.28, force: 1}
  },
  'violin-string': {
    descriptor: {instrument: 'violin-string', note: 69},
    event: {time: 0, kind: 'bow', position: 0.1, velocity: 0.2}
  },
  'cello-string': {
    descriptor: {instrument: 'cello-string', note: 'C'},
    event: {time: 0, kind: 'bow', position: 0.1, velocity: 0.2}
  },
  'piano-note': {
    descriptor: {instrument: 'piano-note', note: 60, stringCount: 2},
    event: {time: 0, kind: 'hammer', position: 0.125, velocity: 3}
  },
  clarinet: {
    descriptor: {instrument: 'clarinet', note: 60},
    event: {time: 0, kind: 'breath', position: 0}
  },
  flute: {
    descriptor: {instrument: 'flute', note: 72},
    event: {time: 0, kind: 'breath', position: 0}
  }
};

test.each(AVAILABLE_KINDS)('%s renders finite, non-silent audio after a JSON round trip', kind => {
  const {descriptor, event} = INSTRUMENTS[kind];
  const decoded: InstrumentDescriptor = JSON.parse(JSON.stringify(descriptor));
  expect(decoded).toEqual(descriptor);
  expect(INSTRUMENT_KINDS).toContain(kind);
  const voice = createInstrumentVoice(decoded, 44100);
  expect(voice.sampleRate).toBe(44100);
  const audio = renderOffline(voice, [event], 0.15, 44100);
  expect(isNumericallyHealthy(audio)).toBe(true);
  expect(audio.some(sample => sample !== 0)).toBe(true);
});

test('accepts physical dimensions in JSON and forwards factory options', () => {
  const marimba = createInstrumentVoice(
    {instrument: 'marimba-bar', lengthMeters: 0.4, modeCount: 3, withResonatorTube: false},
    SAMPLE_RATE
  );
  const harp = createInstrumentVoice(
    {instrument: 'harp-string', physical: {length: 0.55}, profilePointCount: 8},
    SAMPLE_RATE
  );
  expect(marimba.modeCount).toBe(3);
  expect(harp.modeCount).toBe(8);
});

test('rejects an unknown instrument kind', () => {
  expect(() =>
    createInstrumentVoice({instrument: 'theremin'} as unknown as InstrumentDescriptor, SAMPLE_RATE)
  ).toThrow('Unknown instrument kind');
});

test('renders five seconds per available instrument kind faster than real time', () => {
  const rows = AVAILABLE_KINDS.map(kind => {
    const {descriptor, event} = INSTRUMENTS[kind];
    const voice = createInstrumentVoice(descriptor, SAMPLE_RATE);
    const events = Array.from({length: 10}, (_, index) => ({...event, time: index / 2}));
    return {kind, speed: measureRenderSpeed(voice, events, 5, SAMPLE_RATE)};
  });
  console.log(
    `Render speed (seconds of audio per second)\n${rows
      .map(({kind, speed}) => `${kind.padEnd(14)} ${speed.toFixed(1)}×`)
      .join('\n')}`
  );
  for (const {kind, speed} of rows) {
    expect(speed, kind).toBeGreaterThan(1);
  }
});
