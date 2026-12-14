// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  convertBeatsToSeconds,
  convertSecondsToBeats,
  createTempoMap
} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

test('integrates three tempos, with the last duplicate winning', () => {
  const tempoMap = createTempoMap([
    {beat: 6, beatsPerMinute: 240},
    {beat: 2, beatsPerMinute: 90},
    {beat: 0, beatsPerMinute: 120},
    {beat: 2, beatsPerMinute: 60}
  ]);
  expect(tempoMap.changes.map(change => change.beat)).toEqual([0, 2, 6]);
  for (const [beat, seconds] of [
    [-1, -0.5],
    [0, 0],
    [1, 0.5],
    [2, 1],
    [3, 2],
    [6, 5],
    [9, 5.75]
  ]) {
    expect(convertBeatsToSeconds(tempoMap, beat)).toBe(seconds);
    expect(convertSecondsToBeats(tempoMap, seconds)).toBe(beat);
  }
});

test('round trips both factory and structural tempo maps', () => {
  const changes = [
    {beat: 0, beatsPerMinute: 104},
    {beat: 1.25, beatsPerMinute: 123},
    {beat: 8.75, beatsPerMinute: 91}
  ];
  for (const tempoMap of [createTempoMap(changes), {changes}]) {
    for (const beat of [-12.3, 0, 0.14, 1.25, 3.2, 8.75, 101.123]) {
      // Allow 1e-12 beats for floating-point round-off.
      expect(convertSecondsToBeats(tempoMap, convertBeatsToSeconds(tempoMap, beat))).toBeCloseTo(
        beat,
        12
      );
    }
  }
});

test('rejects missing, negative, or non-finite tempo changes', () => {
  expect(() => createTempoMap([])).toThrow(/beat 0/i);
  expect(() => createTempoMap([{beat: 1, beatsPerMinute: 120}])).toThrow(/beat 0/i);
  expect(() => createTempoMap([{beat: 0, beatsPerMinute: Infinity}])).toThrow(/beatsPerMinute/i);
  expect(() => createTempoMap([{beat: NaN, beatsPerMinute: 120}])).toThrow(/beat/i);
});
