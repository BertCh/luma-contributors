// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  convertBeatsToSeconds,
  convertTicksToSeconds,
  parseMidiFile
} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

const formatOne = Uint8Array.from([
  // MThd: format 1, two tracks, 480 PPQ.
  0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 1, 0, 2, 0x01, 0xe0,
  // Track 0: tempo 500000 at 0, 3/4, tempo 1000000 at 960, EOT.
  0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 27, 0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20, 0, 0xff, 0x58, 4, 3, 2,
  24, 8, 0x87, 0x40, 0xff, 0x51, 3, 0x0f, 0x42, 0x40, 0, 0xff, 0x2f, 0,
  // Track 1: name A, program 12, pedal down, note C4 at tick 0.
  0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 43, 0, 0xff, 0x03, 1, 0x41, 0, 0xc0, 12, 0, 0xb0, 64, 127, 0,
  0x90, 60, 100,
  // Running status starts E4 at tick 240 and releases C4 at tick 480.
  0x81, 0x70, 64, 80, 0x81, 0x70, 60, 0,
  // SysEx cancels running status. E4 off at 720; pedal up at 960.
  0, 0xf0, 2, 0x7d, 0xf7, 0x81, 0x70, 0x80, 64, 0, 0x81, 0x70, 0xb0, 64, 0, 0, 0xff, 0x2f, 0
]);

test('reads multi-track tempo, running status, program, and sustain', () => {
  const result = parseMidiFile(formatOne, {
    title: 'Fixture',
    instrumentForPart: ({trackIndex, channel, program, trackName}) =>
      [trackIndex, channel, program, trackName].join('/')
  });
  expect(result).toMatchObject({
    format: 1,
    ticksPerQuarterNote: 480,
    trackNames: ['', 'A'],
    warnings: [],
    tempoChangesInTicks: [
      {tick: 0, microsecondsPerQuarterNote: 500000},
      {tick: 960, microsecondsPerQuarterNote: 1000000}
    ],
    score: {
      title: 'Fixture',
      timeSignature: [3, 4],
      tempoMap: {
        changes: [
          {beat: 0, beatsPerMinute: 120},
          {beat: 2, beatsPerMinute: 60}
        ]
      },
      parts: [
        {
          id: 'track1-channel0',
          instrument: '1/0/12/A',
          notes: [
            {pitch: 60, startBeat: 0, durationBeats: 2, velocity: 100 / 127},
            {pitch: 64, startBeat: 0.5, durationBeats: 1.5, velocity: 80 / 127}
          ]
        }
      ]
    }
  });
  expect(convertTicksToSeconds(1440, 480, result.tempoChangesInTicks)).toBe(2);
  expect(convertBeatsToSeconds(result.score.tempoMap, 3)).toBe(2);
  expect(
    parseMidiFile(formatOne, {applySustainPedal: false}).score.parts[0].notes.map(
      note => note.durationBeats
    )
  ).toEqual([1, 1]);
});

const formatZero = Uint8Array.from([
  // Format 0, single track, PPQ 96; skip an unrelated chunk.
  0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96, 0x4a, 0x55, 0x4e, 0x4b, 0, 0, 0, 1, 0xff,
  0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 26,
  // Two overlapping C4 notes on channel 0, and one on channel 1.
  0, 0x90, 60, 100, 24, 60, 70, 0, 0x91, 60, 50,
  // Note-offs on channel 0 are paired in onset order.
  24, 0x80, 60, 0, 48, 60, 0, 0, 0x81, 60, 0, 0, 0xff, 0x2f, 0
]);

test('splits format 0 by channel and pairs overlapping pitches FIFO', () => {
  const result = parseMidiFile(formatZero.buffer);
  expect(result.format).toBe(0);
  expect(
    result.score.parts.map(part => [
      part.id,
      part.instrument,
      part.notes.map(note => note.durationBeats)
    ])
  ).toEqual([
    ['track0-channel0', 'piano', [0.5, 0.75]],
    ['track0-channel1', 'piano', [0.75]]
  ]);
  expect(convertTicksToSeconds(96, 96, result.tempoChangesInTicks)).toBe(0.5);
});

test('ends sustained notes on a same-channel restrike or at the track end', () => {
  const bytes = Uint8Array.from([
    0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96, 0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 21, 0,
    0xb0, 64, 127, 0, 0x90, 60, 100, 24, 60, 0, 24, 60, 90, 24, 60, 0, 24, 0xff, 0x2f, 0
  ]);
  expect(
    parseMidiFile(bytes).score.parts[0].notes.map(note => [note.startBeat, note.durationBeats])
  ).toEqual([
    [0, 0.5],
    [0.5, 0.5]
  ]);
});

test('reports absolute offsets for bad lengths, divisions and cancelled running status', () => {
  expect(() => parseMidiFile(formatOne.subarray(0, formatOne.length - 1))).toThrow(/offset \d+/i);
  const formatTwo = formatOne.slice();
  formatTwo[9] = 2;
  expect(() => parseMidiFile(formatTwo)).toThrow(/format 2.*offset 8/i);
  const smpte = formatOne.slice();
  smpte[12] = 0xe7;
  expect(() => parseMidiFile(smpte)).toThrow(/smpte.*offset 12/i);
  for (const [status, type] of [
    [0xff, 1],
    [0xf7, 0]
  ]) {
    const payload = status === 0xff ? [0, status, type, 0] : [0, status, 0];
    const bytes = Uint8Array.from([
      0x4d,
      0x54,
      0x68,
      0x64,
      0,
      0,
      0,
      6,
      0,
      0,
      0,
      1,
      0,
      96,
      0x4d,
      0x54,
      0x72,
      0x6b,
      0,
      0,
      0,
      11 + payload.length,
      0,
      0x90,
      60,
      100,
      ...payload,
      1,
      60,
      0,
      0,
      0xff,
      0x2f,
      0
    ]);
    expect(() => parseMidiFile(bytes)).toThrow(/running status.*offset \d+/i);
  }
});
