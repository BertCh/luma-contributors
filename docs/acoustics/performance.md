---
title: Performance
description: Author or parse a score, map notes to physical excitations, and follow the audio clock.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Performance

Import from `@luma-contributors/acoustics/performance`. Use the family to turn a score
into timed instrument actions. The application interprets those actions with
[physical synthesis](./physical-synthesis.md) voices and provides an audio clock.

## Choose an API

| Task | API |
| --- | --- |
| Author a score | `createScore` accepts explicit notes or compact notation per part. Use `parseVoiceNotation` to work with one voice and `parsePitchName`, `formatPitchName`, or `getPitchFrequency` for pitches. |
| Load a score | `parseMidiFile` reads Standard MIDI File bytes and returns the score, part metadata, and tick tempos. `convertTicksToSeconds` converts a tick position using those tempos. |
| Convert musical time | `createTempoMap`, `convertBeatsToSeconds`, and `convertSecondsToBeats`. |
| Schedule instrument actions | `schedulePerformance` produces time-ordered `PerformanceAction` values with instrument profiles, voice indices, releases, and applicable control envelopes. `INSTRUMENT_PROFILES` supplies defaults. |
| Follow playback and plan work | `PerformancePlayhead` maps audio-clock time to score position. `planRenderChunks` and `getChunksToRender` select render-ahead work. |
| Try an example score | `BACH_INVENTION_8_SCORE` and `createBachInvention8Arrangement` provide the two-part score with instrument assignments. |

```ts
import {
  createScore,
  getChunksToRender,
  PerformancePlayhead,
  planRenderChunks,
  schedulePerformance
} from '@luma-contributors/acoustics/performance';

const score = createScore({
  title: 'Two strikes',
  beatsPerMinute: 120,
  parts: [{id: 'bars', instrument: 'marimba', notation: 'C4/4 E4/4'}]
});
const startTime = 10;
const schedule = schedulePerformance(score, {startTime});
const chunks = planRenderChunks(schedule, 0.5, {tailSeconds: 1});
const upcoming = getChunksToRender(chunks, startTime, 1);
const playhead = new PerformancePlayhead({tempoMap: score.tempoMap, audioStartTime: startTime});
const beat = playhead.getBeat(startTime + 0.25);
```

## Timing and physical controls

`ScoreNote` expresses onset and duration in quarter-note beats, pitch as a MIDI note
number, and velocity on a scale from 0 to 1. The tempo map is piecewise constant in beats
per minute. Each segment contributes `beats * 60 / beatsPerMinute` seconds. A tempo map
starts at beat zero, and the last tempo supplied at a duplicate beat takes precedence.
Pitch is mapped to Hz in twelve-tone equal temperament relative to A4.

The scheduler adds `startTime` to score-relative times. An instrument profile maps
velocity and articulation to controls such as mallet speed in m/s, strike force in N,
bow pressure in N, or breath pressure in Pa. Strike force and contact duration follow
velocity power laws based on the profile's reference values. Bow and breath envelopes
describe controls through time. Per-part polyphony assigns the lowest free voice and
can steal the earliest-ending voice when all are occupied.

When syncing animation, call `playhead.getScoreSeconds` with an output timestamp's
`contextTime`. If using the context's current time, `getScoreSecondsAtOutput` can
subtract output latency. Keep scheduled sources and the playhead on the same clock.

## Reference checks

- The tempo map spec checks exact piecewise integration on a three-tempo example,
  including beat 9 at 5.75 seconds. The forward and inverse conversion round-trip
  cases are checked to 12 decimal digits in beats.
  [tempo-map.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/performance/tempo-map.node.spec.ts)
- The MIDI fixture checks that 1,440 ticks at 480 ticks per beat span exactly 2
  seconds across a tempo change. The scheduler spec checks equal-tempered A4 at
  440 Hz and the reference strike's force and contact duration to 9 decimal digits.
  [midi-file.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/performance/midi-file.node.spec.ts),
  [performance-scheduler.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/performance/performance-scheduler.node.spec.ts)

## Limits

The MIDI reader supports format 0 and 1 files with ticks per quarter note. It
rejects format 2 and SMPTE timing. Score scheduling uses configured articulation
and instrument profiles, with a piano profile fallback for unknown instruments.

Chunk planning returns time ranges and actions for the application to render. It
does not run workers or create audio sources. Keep render state across chunks
for sustained sounds, and use `tailSeconds` when a planned score needs space for
decay after its final notes. For interactive synthesis, forward the scheduled
events to an audio renderer on the same clock.
