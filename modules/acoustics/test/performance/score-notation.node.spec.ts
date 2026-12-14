// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createScore,
  formatPitchName,
  getPitchFrequency,
  parsePitchName,
  parseVoiceNotation
} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

test('parses scientific pitch, spellings across octaves and double accidentals', () => {
  expect(['C4', 'A4', 'Bb3', 'C#5', 'B#3', 'Ebb4', 'F##4'].map(parsePitchName)).toEqual([
    60, 69, 58, 73, 60, 62, 67
  ]);
  for (let pitch = 0; pitch <= 127; pitch++) {
    expect(parsePitchName(formatPitchName(pitch))).toBe(pitch);
  }
  expect(() => parsePitchName('Cb-1')).toThrow(/Cb-1/);
  expect(getPitchFrequency(57)).toBe(220);
  expect(getPitchFrequency(81, 442)).toBe(884);
  // Equal-tempered middle C, within 1e-9 Hz of the closed-form reference.
  expect(getPitchFrequency(60)).toBeCloseTo(261.6255653006, 9);
});

test('parses dotted notes, ties, triplets, rests, chords and optional suffixes', () => {
  const notes = parseVoiceNotation(
    'r/16 C4/4~C4/8 D4/8.. E4/8t [C4 E4 G4]/2!accent@0.7 F4/16@0.5!staccato',
    {
      voice: 'upper',
      startBeat: 2,
      defaultVelocity: 0.6
    }
  );
  expect(notes.map(note => note.pitch)).toEqual([60, 62, 64, 60, 64, 67, 65]);
  expect(notes[0]).toMatchObject({
    startBeat: 2.25,
    durationBeats: 1.5,
    velocity: 0.6,
    voice: 'upper'
  });
  expect(notes[1]).toMatchObject({startBeat: 3.75, durationBeats: 0.875});
  // A triplet eighth lasts 1/3 beat, within 1e-12 beats of the reference.
  expect(notes[2].durationBeats).toBeCloseTo(1 / 3, 12);
  expect(
    notes.slice(3, 6).map(note => [note.durationBeats, note.velocity, note.articulation])
  ).toEqual(Array.from({length: 3}, () => [2, 0.7, 'accent']));
  expect(notes.slice(3, 6).every(note => note.startBeat === notes[3].startBeat)).toBe(true);
  expect(notes[6]).toMatchObject({durationBeats: 0.25, velocity: 0.5, articulation: 'staccato'});
});

test('checks pickup, internal, and final bars and reports syntax locations', () => {
  const notes = parseVoiceNotation('C4/8 ~ | C4/2. |', {
    voice: 'upper',
    beatsPerMeasure: 3,
    pickupBeats: 0.5
  });
  expect(notes).toEqual([
    {pitch: 60, startBeat: 0, durationBeats: 3.5, velocity: 0.8, voice: 'upper'}
  ]);
  expect(() => parseVoiceNotation('C4/2. | r/4', {voice: 'upper', beatsPerMeasure: 3})).toThrow(
    /bar 2.*1 beat/i
  );
  expect(() => parseVoiceNotation('C4/8 ~ D4/4', {voice: 'upper'})).toThrow(/D4\/4.*index 2/i);
  expect(() => parseVoiceNotation('C4/8 BOGUS', {voice: 'upper'})).toThrow(/BOGUS.*index 1/i);
});

test('authors a score from both notation and explicit notes', () => {
  const score = createScore({
    title: 'Duet',
    composer: 'Composer',
    beatsPerMinute: 90,
    timeSignature: [3, 4],
    parts: [
      {id: 'upper', instrument: 'piano', notation: 'C4/2.'},
      {
        id: 'lower',
        instrument: 'harp',
        notes: [{pitch: 48, startBeat: 0, durationBeats: 3, velocity: 0.5, voice: 'lower'}]
      }
    ]
  });
  expect(score).toMatchObject({
    title: 'Duet',
    composer: 'Composer',
    tempoMap: {changes: [{beat: 0, beatsPerMinute: 90}]}
  });
  expect(score.parts.map(part => [part.notes[0].voice, part.notes[0].pitch])).toEqual([
    ['upper', 60],
    ['lower', 48]
  ]);
});

test('preserves the length of an authored part that ends with rests', () => {
  const score = createScore({
    title: 'Trailing rests',
    beatsPerMinute: 120,
    timeSignature: [3, 4],
    parts: [{id: 'upper', instrument: 'piano', notation: 'C4/4 r/2 | r/2.'}]
  });
  expect(score.parts[0]).toMatchObject({
    durationBeats: 6,
    notes: [{startBeat: 0, durationBeats: 1}]
  });
});
