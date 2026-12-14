// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BACH_INVENTION_8_SCORE,
  createBachInvention8Arrangement
} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

const bach = {BACH_INVENTION_8_SCORE, createBachInvention8Arrangement};
const testBach = test;
const UPPER_NOTE_COUNT = 297;
const LOWER_NOTE_COUNT = 301;

testBach('plays the complete 34 measures with two monophonic voices and the opening canon', () => {
  const score = bach.BACH_INVENTION_8_SCORE!;
  expect(score.timeSignature).toEqual([3, 4]);
  expect(score.tempoMap.changes).toEqual([{beat: 0, beatsPerMinute: 104}]);
  const [upper, lower] = score.parts;
  expect(score.parts.map(part => [part.id, part.instrument])).toEqual([
    ['upper', 'piano'],
    ['lower', 'piano']
  ]);
  expect(upper.notes.slice(0, 6).map(note => note.pitch)).toEqual([65, 69, 65, 72, 65, 77]);
  expect(upper.notes[0].startBeat).toBe(0.5);
  expect(lower.notes[0].startBeat).toBe(3.5);
  expect(
    lower.notes
      .filter(note => note.startBeat < 9)
      .map(note => [note.pitch, note.startBeat, note.durationBeats])
  ).toEqual(
    upper.notes
      .filter(note => note.startBeat < 6)
      .map(note => [note.pitch - 12, note.startBeat + 3, note.durationBeats])
  );
  for (const part of score.parts) {
    let previousEnd = 0;
    let previousStart = Number.NaN;
    for (const note of part.notes) {
      // Monophonic voices, except the final F major chord (simultaneous onsets) in the upper voice.
      if (note.startBeat !== previousStart) {
        expect(note.startBeat).toBeGreaterThanOrEqual(previousEnd);
      }
      previousStart = note.startBeat;
      expect(note.durationBeats).toBeGreaterThan(0);
      previousEnd = note.startBeat + note.durationBeats;
    }
    expect(previousEnd).toBeLessThanOrEqual(102);
    expect(part.durationBeats).toBe(102);
    expect((part.notes.at(-1)?.pitch ?? NaN) % 12).toBe(5);
  }
});

testBach(
  'matches the hand-transcribed note counts and structural landmarks of the 1853 edition',
  () => {
    const [upper, lower] = bach.BACH_INVENTION_8_SCORE.parts;
    // Counts derived from the transcription (rests excluded; the final chord counts three notes).
    expect([upper.notes.length, lower.notes.length]).toEqual([UPPER_NOTE_COUNT, LOWER_NOTE_COUNT]);
    const pitchesAt = (part: typeof upper, beat: number) =>
      part.notes.filter(note => note.startBeat === beat).map(note => note.pitch);
    // Measure 12 cadence on C (upper C5 quarter, lower subject entry on C3 after an eighth rest).
    expect(pitchesAt(upper, 33)).toEqual([72]);
    expect(pitchesAt(lower, 33.5)).toEqual([48]);
    // Measure 15: diminished harmony with E flat 4 over F sharp 3 in the lower voice.
    expect(pitchesAt(lower, 42)).toEqual([63]);
    expect(pitchesAt(lower, 42.5)).toEqual([54]);
    // Final measure: F major triad A3 C4 F4 over F2.
    expect(pitchesAt(upper, 99).sort()).toEqual([57, 60, 65]);
    expect(pitchesAt(lower, 99)).toEqual([41]);
  }
);

testBach('assigns instruments with notes inside their ranges', () => {
  const createBachInvention8Arrangement = bach.createBachInvention8Arrangement!;
  for (const [arrangement, expected] of [
    ['piano', ['piano', 'piano']],
    ['percussion', ['marimba', 'piano']],
    ['harpAndMarimba', ['marimba', 'harp']]
  ] as const) {
    const score = createBachInvention8Arrangement(arrangement);
    expect(score.parts.map(part => part.instrument)).toEqual(expected);
    for (const part of score.parts) {
      const [minimum, maximum] =
        part.instrument === 'marimba'
          ? [33, 96]
          : part.instrument === 'harp'
            ? [23, 103]
            : [21, 108];
      expect(Math.min(...part.notes.map(note => note.pitch))).toBeGreaterThanOrEqual(minimum);
      expect(Math.max(...part.notes.map(note => note.pitch))).toBeLessThanOrEqual(maximum);
    }
  }
  expect(createBachInvention8Arrangement().parts.map(part => part.instrument)).toEqual([
    'marimba',
    'piano'
  ]);
});
