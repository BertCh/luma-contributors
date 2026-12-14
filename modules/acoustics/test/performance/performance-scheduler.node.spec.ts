// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  PerformancePlayhead,
  createScore,
  createTempoMap,
  getChunksToRender,
  planRenderChunks,
  schedulePerformance
} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

const score = createScore({
  title: 'Ensemble',
  beatsPerMinute: 120,
  parts: [
    {id: 'bars', instrument: 'marimba', notation: 'A4/4@0 A4/4@0.5 A4/4@1'},
    {id: 'bow', instrument: 'violin', notation: 'A4/4!staccato A4/4!legato'},
    {id: 'keys', instrument: 'piano', notation: '[C4 E4 G4]/2'}
  ]
});

test('maps notes to physical controls and allocates the lowest free or earliest-ending voice', () => {
  const schedule = schedulePerformance(score, {startTime: 10, profiles: {piano: {polyphony: 2}}});
  expect(
    schedule.actions.map(action => [
      action.time,
      action.partId,
      action.event.kind,
      action.voiceIndex
    ])
  ).toEqual([
    [10, 'bars', 'strike', 0],
    [10, 'bow', 'bow', 0],
    [10, 'keys', 'hammer', 0],
    [10, 'keys', 'hammer', 1],
    [10, 'keys', 'hammer', 0],
    [10.5, 'bars', 'strike', 1],
    [10.5, 'bow', 'bow', 0],
    [11, 'bars', 'strike', 2]
  ]);
  expect(schedule.voiceStealCount['keys']).toBe(1);
  const strikes = schedule.actions.filter(action => action.partId === 'bars');
  expect(strikes[0]).toMatchObject({
    pitch: 69,
    frequency: 440,
    event: {position: 0.5, velocity: 0.5}
  });
  expect(strikes[1].event.velocity).toBe(2.25);
  expect(strikes[2].event.velocity).toBe(4);
  expect(strikes[1].event.force ?? NaN).toBeGreaterThan(strikes[0].event.force ?? NaN);
  expect(strikes[2].event.force ?? NaN).toBeGreaterThan(strikes[1].event.force ?? NaN);
  // At 4 m/s, the 8 N reference and 2 ms reference give these values within 1e-9 SI units.
  expect(strikes[2].event.force).toBeCloseTo(42.2242531447, 9);
  expect(strikes[2].event.duration).toBeCloseTo(0.0015157165665, 9);
  const [shortBow, legatoBow] = schedule.actions.filter(action => action.partId === 'bow');
  expect(shortBow.event.duration).toBe(0.25);
  expect(shortBow.releaseTime).toBe(10.5);
  expect(legatoBow.event.duration).toBe(0.525);
  expect(shortBow.envelope?.times).toEqual([0, 0.02, 0.22, 0.25]);
  expect(shortBow.envelope?.values).toEqual([
    0,
    shortBow.event.pressure,
    shortBow.event.pressure,
    0
  ]);
  expect(schedule.duration).toBe(3);
});

test('steals the earliest-ending voice and then reuses the lowest available slot', () => {
  const staggered = createScore({
    title: 'Voice allocation',
    beatsPerMinute: 120,
    parts: [
      {
        id: 'keys',
        instrument: 'piano',
        notes: [
          {voice: 'keys', startBeat: 3, durationBeats: 1, pitch: 69, velocity: 1},
          {voice: 'keys', startBeat: 0, durationBeats: 3, pitch: 60, velocity: 1},
          {voice: 'keys', startBeat: 0, durationBeats: 1, pitch: 64, velocity: 1},
          {voice: 'keys', startBeat: 0.5, durationBeats: 0.5, pitch: 67, velocity: 1}
        ]
      }
    ]
  });
  const schedule = schedulePerformance(staggered, {
    profiles: {piano: {polyphony: 2, releaseTail: 0}}
  });
  expect(
    schedule.actions.map(action => [action.noteIndex, action.voiceIndex, action.soundingUntil])
  ).toEqual([
    [1, 0, 1.5],
    [2, 1, 0.25],
    [3, 1, 0.5],
    [0, 0, 2]
  ]);
  expect(schedule.voiceStealCount).toEqual({keys: 1});
});

test('maps wind pressure, pizzicato, and piano damper controls', () => {
  const ensemble = createScore({
    title: 'Controls',
    beatsPerMinute: 120,
    parts: [
      {id: 'flute', instrument: 'flute', notation: 'C4/4@0.5'},
      {id: 'reed', instrument: 'clarinet', notation: 'C4/4@0.5'},
      {id: 'string', instrument: 'cello', notation: 'C4/4!pizzicato@1'},
      {id: 'keys', instrument: 'piano', notation: 'C4/4!legato D4/4@1!accent'}
    ]
  });
  const actions = schedulePerformance(ensemble, {sustainExtension: 0.25}).actions;
  expect(actions[0].event).toMatchObject({kind: 'breath', pressure: 600});
  expect(actions[1].event).toMatchObject({kind: 'breath', pressure: 2750});
  expect(actions[0].envelope?.values).toEqual([0, 600, 600, 0]);
  expect(actions[2].event).toMatchObject({kind: 'pluck', force: 8});
  expect(actions[2].releaseTime).toBeUndefined();
  expect(actions[3].releaseTime).toBeUndefined();
  expect(actions[4]).toMatchObject({releaseTime: 1.25, event: {velocity: 5, duration: 0.5}});
});

test('partitions half-open render chunks and tracks sustain across boundaries', () => {
  const schedule = schedulePerformance(score, {startTime: 10, profiles: {piano: {polyphony: 2}}});
  const chunks = planRenderChunks(schedule, 0.5, {tailSeconds: 0.2});
  expect(chunks[0].startTime).toBe(10);
  expect(chunks.at(-1)?.endTime).toBe(13.2);
  expect(chunks.flatMap(chunk => chunk.actions)).toEqual(schedule.actions);
  for (let index = 1; index < chunks.length; index++) {
    expect(chunks[index].startTime).toBe(chunks[index - 1].endTime);
  }
  // The first bow stops at this boundary when its monophonic voice is reassigned.
  expect(chunks[1].sustainingActions).toEqual([0, 3, 4]);
  expect(chunks[1].actions.map(action => action.time)).toEqual([10.5, 10.5]);
  expect(getChunksToRender(chunks, 10.5, 1).map(chunk => chunk.index)).toEqual([1, 2]);
  expect(getChunksToRender(chunks, 10.6, 0)).toEqual([]);
  expect(() => planRenderChunks(score, 0)).toThrow(/chunkSeconds/);
});

test('maps the audio clock across a tempo change, playback rate, seek and output latency', () => {
  const playhead = new PerformancePlayhead({
    tempoMap: createTempoMap([
      {beat: 0, beatsPerMinute: 120},
      {beat: 2, beatsPerMinute: 60}
    ]),
    audioStartTime: 10,
    playbackRate: 2,
    outputLatency: 0.25
  });
  expect(playhead.getScoreSeconds(9)).toBe(0);
  expect(playhead.getBeat(10.5)).toBe(2);
  expect(playhead.getBeat(11)).toBe(3);
  expect(playhead.getAudioTime(3)).toBe(11);
  expect(playhead.getMeasure(11, 3)).toEqual({measure: 2, beat: 1});
  expect(playhead.getScoreSecondsAtOutput(11.25)).toBe(2);
  expect(playhead.getScoreSecondsAtOutput(11.5, 0.5)).toBe(2);
  playhead.seek(3, 30);
  expect(playhead.getBeat(30)).toBe(4);
  expect(playhead.getAudioTime(5)).toBe(30.5);
});

test('includes authored rests in render planning', () => {
  const silentEnding = createScore({
    title: 'Silence',
    beatsPerMinute: 120,
    parts: [{id: 'violin', instrument: 'violin', notation: 'C4/4 r/1'}]
  });
  const schedule = schedulePerformance(silentEnding, {startTime: 10});
  expect(schedule.duration).toBe(2.5);
  expect(planRenderChunks(schedule, 1).map(chunk => chunk.endTime)).toEqual([11, 12, 12.5]);
});
