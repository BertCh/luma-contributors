// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent, ExcitationKind} from '../physical-synthesis/excitation';
import type {ControlEnvelope, PerformanceAction} from './performance-action';
import {getPitchFrequency} from './score-notation';
import type {Articulation, Score, ScoreNote, TempoMap} from './score-types';
import {convertBeatsToSeconds, convertSecondsToBeats, createTempoMap} from './tempo-map';

/** Empirical gesture mapping and voice allocation settings for an instrument. */
export interface InstrumentPerformanceProfile {
  /** Physical exciter for ordinary notes. */
  excitation: ExcitationKind;
  /** Maximum number of independent simultaneous voices in a part. */
  polyphony: number;
  /** Time in seconds a voice stays busy after its nominal excitation or release. */
  releaseTail: number;
  /** Lowest mallet, hammer or bow speed, in metres per second. */
  minimumVelocity?: number;
  /** Highest mallet, hammer or bow speed, in metres per second. */
  maximumVelocity?: number;
  /** Strike force in newtons at one metre per second. */
  forceAtOneMetrePerSecond?: number;
  /** Strike contact duration in seconds at one metre per second. */
  contactDurationAtOneMetrePerSecond?: number;
  /** Low-velocity pluck force in newtons. */
  minimumForce?: number;
  /** High-velocity pluck force in newtons. */
  maximumForce?: number;
  /** Low-velocity bow force in newtons or blowing pressure in pascals. */
  minimumPressure?: number;
  /** High-velocity bow force in newtons or blowing pressure in pascals. */
  maximumPressure?: number;
  /** Excitation position as a fraction of bar length, drum radius, string length or bore length. */
  position?: number;
  /** Closest pluck position to the bridge, as a fraction of string length. */
  minimumPluckPosition?: number;
  /** Farthest pluck position from the bridge, as a fraction of string length. */
  maximumPluckPosition?: number;
}

const MALLET_PROFILE = {
  excitation: 'strike',
  polyphony: 16,
  releaseTail: 1.5,
  minimumVelocity: 0.5,
  maximumVelocity: 4,
  forceAtOneMetrePerSecond: 8,
  contactDurationAtOneMetrePerSecond: 0.002,
  position: 0.5
} as const;
const PLUCK_PROFILE = {
  excitation: 'pluck',
  polyphony: 24,
  releaseTail: 2,
  minimumForce: 1,
  maximumForce: 8,
  minimumPluckPosition: 0.12,
  maximumPluckPosition: 0.3
} as const;
const BOW_PROFILE = {
  excitation: 'bow',
  polyphony: 1,
  releaseTail: 0.12,
  minimumVelocity: 0.1,
  maximumVelocity: 0.6,
  minimumPressure: 0.2,
  maximumPressure: 1.5,
  position: 0.1
} as const;
const PIANO_PROFILE = {
  excitation: 'hammer',
  polyphony: 32,
  releaseTail: 2,
  minimumVelocity: 0.5,
  maximumVelocity: 5,
  position: 0.125
} as const;
const FLUTE_PROFILE = {
  excitation: 'breath',
  polyphony: 1,
  releaseTail: 0.15,
  minimumPressure: 200,
  maximumPressure: 1000,
  position: 0
} as const;

const EXCITATION_DEFAULTS = {
  strike: MALLET_PROFILE,
  pluck: PLUCK_PROFILE,
  bow: BOW_PROFILE,
  hammer: PIANO_PROFILE,
  breath: FLUTE_PROFILE
};

/** Default physical gesture and voice settings indexed by score instrument name. */
export const INSTRUMENT_PROFILES: Record<string, InstrumentPerformanceProfile> = {
  marimba: {...MALLET_PROFILE},
  xylophone: {...MALLET_PROFILE, releaseTail: 0.6, position: 0.48},
  vibraphone: {...MALLET_PROFILE, releaseTail: 4},
  glockenspiel: {...MALLET_PROFILE, releaseTail: 3, position: 0.48},
  tubularBells: {...MALLET_PROFILE, releaseTail: 6, position: 0.12},
  gong: {...MALLET_PROFILE, polyphony: 2, releaseTail: 6, position: 0.4},
  timpani: {...MALLET_PROFILE, polyphony: 4, releaseTail: 2, position: 0.3},
  drum: {...MALLET_PROFILE, polyphony: 8, releaseTail: 0.6, position: 0.3},
  piano: {...PIANO_PROFILE},
  harp: {...PLUCK_PROFILE},
  guitar: {...PLUCK_PROFILE, polyphony: 6, releaseTail: 1.5},
  violin: {...BOW_PROFILE},
  cello: {...BOW_PROFILE},
  flute: {...FLUTE_PROFILE},
  clarinet: {...FLUTE_PROFILE, minimumPressure: 1500, maximumPressure: 4000}
};

/** Audio clock and instrument overrides for a performance. */
export interface PerformanceScheduleOptions {
  /** Audio-clock seconds assigned to beat zero. Defaults to zero. */
  startTime?: number;
  /** Profile fields to override by instrument name. Unknown instruments use the piano profile as a fallback. */
  profiles?: Record<string, Partial<InstrumentPerformanceProfile>>;
  /** Seconds to extend piano damper releases. Defaults to zero. */
  sustainExtension?: number;
}

/** Scheduled excitations and their allocation totals. */
export interface PerformanceSchedule {
  /** Excitations sorted by audio-clock seconds, then by score part order. */
  actions: PerformanceAction[];
  /** Duration in seconds from beat zero through the written ending and any remaining release tails. */
  duration: number;
  /** Count of busy voice assignments per part. */
  voiceStealCount: Record<string, number>;
  /** Audio-clock seconds of beat zero. Structural schedules may omit it to use zero. */
  startTime?: number;
}

/** One contiguous half-open audio-clock interval to render ahead. */
export interface RenderChunk {
  /** Zero-based chunk index. */
  index: number;
  /** Inclusive chunk start in audio-clock seconds. */
  startTime: number;
  /** Exclusive chunk end in audio-clock seconds. */
  endTime: number;
  /** Excitations whose onsets belong to this interval. */
  actions: PerformanceAction[];
  /** Indices into the schedule of earlier excitations still sounding at the chunk start. */
  sustainingActions: number[];
}

/** Bounds for render-ahead planning. */
export interface PerformanceRenderChunkOptions {
  /** Start of the first chunk in audio-clock seconds. Also anchors beat zero when given a score. */
  startTime?: number;
  /** Additional seconds of trailing silence or downstream effects. Defaults to zero. */
  tailSeconds?: number;
}

/** Playhead clock origin, transport rate, and output latency. */
export interface PerformancePlayheadOptions {
  /** Tempo map in quarter-note beats. */
  tempoMap: TempoMap;
  /** Audio-clock seconds of the transport anchor. */
  audioStartTime: number;
  /** Score seconds at the transport anchor. Defaults to zero. */
  scoreStartSeconds?: number;
  /** Score seconds per elapsed audio-clock second. Defaults to one. */
  playbackRate?: number;
  /** Default output latency in seconds for getScoreSecondsAtOutput. Defaults to zero. */
  outputLatency?: number;
}

/** One-based measure and beat at the playhead. */
export interface PerformanceMeasurePosition {
  /** One-based measure number. */
  measure: number;
  /** One-based, potentially fractional quarter-note beat within the measure. */
  beat: number;
}

/** Converts score notes to physical excitations on the audio clock and assigns their voice slots. */
export function schedulePerformance(
  score: Score,
  {startTime = 0, profiles, sustainExtension = 0}: PerformanceScheduleOptions = {}
): PerformanceSchedule {
  if (!Number.isFinite(startTime) || !Number.isFinite(sustainExtension) || sustainExtension < 0) {
    throw new RangeError(
      'startTime must be finite and sustainExtension must be finite and nonnegative'
    );
  }

  const tempoMap = createTempoMap(score.tempoMap.changes);
  const actions: PerformanceAction[] = [];
  const stealCounts: [string, number][] = [];
  let scoreEnd = startTime;
  for (const part of score.parts) {
    if (part.durationBeats !== undefined) {
      const partEnd = startTime + convertBeatsToSeconds(tempoMap, part.durationBeats);
      if (!Number.isFinite(partEnd) || part.durationBeats < 0) {
        throw new RangeError(`Part "${part.id}" requires a finite nonnegative durationBeats`);
      }
      scoreEnd = Math.max(scoreEnd, partEnd);
    }
    const profile = getInstrumentProfile(part.instrument, profiles);
    if (
      !Number.isSafeInteger(profile.polyphony) ||
      profile.polyphony < 1 ||
      !Number.isFinite(profile.releaseTail) ||
      profile.releaseTail < 0
    ) {
      throw new RangeError(
        `Instrument "${part.instrument}" requires positive integer polyphony and finite nonnegative releaseTail`
      );
    }
    const voices: PerformanceAction[] = [];
    let stealCount = 0;
    const orderedNoteIndices = part.notes.map((_, index) => index);
    orderedNoteIndices.sort(
      (left, right) => part.notes[left].startBeat - part.notes[right].startBeat
    );
    for (const noteIndex of orderedNoteIndices) {
      const note = part.notes[noteIndex];
      const onsetSeconds = convertBeatsToSeconds(tempoMap, note.startBeat);
      const endSeconds = convertBeatsToSeconds(tempoMap, note.startBeat + note.durationBeats);
      const time = startTime + onsetSeconds;
      const noteEnd = startTime + endSeconds;
      const noteDuration = endSeconds - onsetSeconds;
      if (
        !Number.isFinite(time) ||
        !Number.isFinite(noteEnd) ||
        !Number.isFinite(noteDuration) ||
        noteDuration < 0 ||
        !Number.isFinite(note.velocity) ||
        !Number.isFinite(note.pitch)
      ) {
        throw new RangeError(
          `Part "${part.id}" note ${noteIndex} has invalid timing, pitch or velocity`
        );
      }
      const action = createAction(
        note,
        time,
        noteEnd,
        noteDuration,
        profile,
        noteIndex,
        part.id,
        sustainExtension
      );
      const voiceIndex = selectVoice(voices, profile.polyphony, time);
      const previousAction = voices[voiceIndex];
      if (previousAction && getSoundingEnd(previousAction) > time) {
        // Reassign the voice at the new onset. Monophonic instruments always reconnect voice zero.
        previousAction.soundingUntil = time;
        stealCount++;
      }
      action.voiceIndex = voiceIndex;
      action.soundingUntil = getSoundingEnd(action) + profile.releaseTail;
      voices[voiceIndex] = action;
      actions.push(action);
    }
    stealCounts.push([part.id, stealCount]);
  }
  actions.sort((left, right) => left.time - right.time);
  const endTime = actions.reduce((end, action) => Math.max(end, getSoundingEnd(action)), scoreEnd);
  return {
    actions,
    duration: endTime - startTime,
    voiceStealCount: Object.fromEntries(stealCounts),
    startTime
  };
}

/** Partitions a score or schedule into contiguous render-ahead chunks, clipping the last chunk to the end. */
export function planRenderChunks(
  scoreOrSchedule: Score | PerformanceSchedule,
  chunkSeconds: number,
  {startTime, tailSeconds = 0}: PerformanceRenderChunkOptions = {}
): RenderChunk[] {
  if (!Number.isFinite(chunkSeconds) || chunkSeconds <= 0) {
    throw new RangeError('chunkSeconds must be finite and positive');
  }
  if (
    !Number.isFinite(tailSeconds) ||
    tailSeconds < 0 ||
    (startTime !== undefined && !Number.isFinite(startTime))
  ) {
    throw new RangeError('tailSeconds must be finite and nonnegative and startTime must be finite');
  }
  const schedule =
    'actions' in scoreOrSchedule
      ? scoreOrSchedule
      : schedulePerformance(scoreOrSchedule, {startTime});
  const origin = schedule.startTime ?? startTime ?? 0;
  let chunkStart = startTime ?? origin;
  const scheduleEnd = origin + schedule.duration + tailSeconds;
  if (!Number.isFinite(scheduleEnd)) {
    throw new RangeError('The render range must have a finite end');
  }
  const chunkOrigin = chunkStart;
  const chunks: RenderChunk[] = [];
  let nextAction = 0;
  let sustainingActions: number[] = [];
  while (chunkStart < scheduleEnd) {
    const index = chunks.length;
    const endTime = Math.min(scheduleEnd, chunkOrigin + (index + 1) * chunkSeconds);
    if (endTime <= chunkStart) {
      throw new RangeError('chunkSeconds is too small for this audio-clock range');
    }

    // Only previously discovered actions can survive into this boundary.
    sustainingActions = sustainingActions.filter(
      actionIndex => getSoundingEnd(schedule.actions[actionIndex]) > chunkStart
    );
    while (nextAction < schedule.actions.length && schedule.actions[nextAction].time < chunkStart) {
      if (getSoundingEnd(schedule.actions[nextAction]) > chunkStart) {
        sustainingActions.push(nextAction);
      }
      nextAction++;
    }
    const firstAction = nextAction;
    const nextSustainingActions = sustainingActions.slice();
    while (nextAction < schedule.actions.length && schedule.actions[nextAction].time < endTime) {
      if (getSoundingEnd(schedule.actions[nextAction]) > endTime) {
        nextSustainingActions.push(nextAction);
      }
      nextAction++;
    }
    chunks.push({
      index,
      startTime: chunkStart,
      endTime,
      actions: schedule.actions.slice(firstAction, nextAction),
      sustainingActions
    });
    sustainingActions = nextSustainingActions;
    chunkStart = endTime;
  }
  return chunks;
}

/** Finds the render chunks intersecting [audioTime, audioTime + lookAheadSeconds), in order. */
export function getChunksToRender(
  chunks: readonly RenderChunk[],
  audioTime: number,
  lookAheadSeconds: number
): RenderChunk[] {
  if (!Number.isFinite(audioTime) || !Number.isFinite(lookAheadSeconds) || lookAheadSeconds < 0) {
    throw new RangeError(
      'audioTime must be finite and lookAheadSeconds must be finite and nonnegative'
    );
  }
  const endTime = audioTime + lookAheadSeconds;
  if (endTime <= audioTime) {
    return [];
  }
  let lower = 0;
  let upper = chunks.length;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (chunks[middle].endTime <= audioTime) {
      lower = middle + 1;
    } else {
      upper = middle;
    }
  }
  let endIndex = lower;
  while (endIndex < chunks.length && chunks[endIndex].startTime < endTime) {
    endIndex++;
  }
  return chunks.slice(lower, endIndex);
}

/** Maps an affine audio-clock transport to score seconds, tempo, and measure positions. */
export class PerformancePlayhead {
  private readonly tempoMap: TempoMap;
  private readonly playbackRate: number;
  private readonly outputLatency: number;
  private audioStartTime: number;
  private scoreStartSeconds: number;

  /** Anchors a score to the same audio clock as AudioSourceProperties.when. */
  constructor({
    tempoMap,
    audioStartTime,
    scoreStartSeconds = 0,
    playbackRate = 1,
    outputLatency = 0
  }: PerformancePlayheadOptions) {
    if (!Number.isFinite(playbackRate) || playbackRate <= 0) {
      throw new RangeError('playbackRate must be finite and positive');
    }
    validateLatency(outputLatency);
    this.tempoMap = createTempoMap(tempoMap.changes);
    this.playbackRate = playbackRate;
    this.outputLatency = outputLatency;
    this.audioStartTime = audioStartTime;
    this.scoreStartSeconds = scoreStartSeconds;
    this.seek(scoreStartSeconds, audioStartTime);
  }

  /** Maps audio-clock seconds to score seconds, clamping any negative score position to zero. */
  getScoreSeconds(audioTime: number): number {
    return Math.max(
      0,
      this.scoreStartSeconds + (audioTime - this.audioStartTime) * this.playbackRate
    );
  }

  /**
   * Maps Web Audio output time to audible score seconds. Prefer getScoreSeconds with
   * getOutputTimestamp().contextTime (already compensated). Otherwise pass currentTime and
   * outputLatency to this method, or pass currentTime - outputLatency to getScoreSeconds.
   */
  getScoreSecondsAtOutput(contextTime: number, outputLatency = this.outputLatency): number {
    validateLatency(outputLatency);
    return this.getScoreSeconds(contextTime - outputLatency);
  }

  /** Maps audio-clock seconds to quarter-note beats from the beginning of the score. */
  getBeat(audioTime: number): number {
    return convertSecondsToBeats(this.tempoMap, this.getScoreSeconds(audioTime));
  }

  /** Maps a quarter-note beat to audio-clock seconds, clamping negative beats to zero. */
  getAudioTime(beat: number): number {
    const seconds = convertBeatsToSeconds(this.tempoMap, Math.max(0, beat));
    return this.audioStartTime + (seconds - this.scoreStartSeconds) / this.playbackRate;
  }

  /** Finds the one-based measure and fractional beat given a bar length in quarter-note beats. */
  getMeasure(audioTime: number, beatsPerMeasure: number): PerformanceMeasurePosition {
    if (!Number.isFinite(beatsPerMeasure) || beatsPerMeasure <= 0) {
      throw new RangeError('beatsPerMeasure must be finite and positive');
    }
    const beat = this.getBeat(audioTime);
    const measureIndex = Math.floor(beat / beatsPerMeasure);
    return {measure: measureIndex + 1, beat: beat - measureIndex * beatsPerMeasure + 1};
  }

  /** Reanchors the playback rate at a score position and audio-clock time, both in seconds. */
  seek(scoreSeconds: number, audioTime: number): void {
    if (!Number.isFinite(scoreSeconds) || !Number.isFinite(audioTime)) {
      throw new RangeError('scoreSeconds and audioTime must be finite');
    }
    this.audioStartTime = audioTime;
    this.scoreStartSeconds = Math.max(0, scoreSeconds);
  }
}

function validateLatency(outputLatency: number): void {
  if (!Number.isFinite(outputLatency) || outputLatency < 0) {
    throw new RangeError('outputLatency must be finite and nonnegative');
  }
}

function getInstrumentProfile(
  instrument: string,
  overrides: PerformanceScheduleOptions['profiles']
): InstrumentPerformanceProfile {
  const original = Object.hasOwn(INSTRUMENT_PROFILES, instrument)
    ? INSTRUMENT_PROFILES[instrument]
    : undefined;
  const override =
    overrides && Object.hasOwn(overrides, instrument) ? overrides[instrument] : undefined;
  if (!override) {
    return original ?? PIANO_PROFILE;
  }
  const excitation = override.excitation ?? original?.excitation ?? 'hammer';
  const base = original?.excitation === excitation ? original : EXCITATION_DEFAULTS[excitation];
  return {
    ...base,
    ...override,
    excitation,
    polyphony: override.polyphony ?? base.polyphony,
    releaseTail: override.releaseTail ?? base.releaseTail
  };
}

function selectVoice(
  voices: readonly PerformanceAction[],
  polyphony: number,
  time: number
): number {
  let earliestEnd = Infinity;
  let earliestIndex = 0;
  for (let index = 0; index < voices.length; index++) {
    const endTime = getSoundingEnd(voices[index]);
    if (endTime <= time) {
      return index;
    }
    if (endTime < earliestEnd) {
      earliestEnd = endTime;
      earliestIndex = index;
    }
  }
  return voices.length < polyphony ? voices.length : earliestIndex;
}

function getSoundingEnd(action: PerformanceAction): number {
  return action.soundingUntil ?? action.releaseTime ?? action.time + (action.event.duration ?? 0);
}

function createAction(
  note: ScoreNote,
  time: number,
  noteEnd: number,
  noteDuration: number,
  profile: InstrumentPerformanceProfile,
  noteIndex: number,
  partId: string,
  sustainExtension: number
): PerformanceAction {
  const articulation = note.articulation;
  const velocity = Math.max(0, Math.min(1, note.velocity));
  const accent = articulation === 'accent';
  const isString =
    profile.excitation === 'hammer' ||
    profile.excitation === 'pluck' ||
    profile.excitation === 'bow';
  const kind = articulation === 'pizzicato' && isString ? 'pluck' : profile.excitation;
  const event: ExcitationEvent = {time, kind, position: profile.position ?? 0};
  const action: PerformanceAction = {
    time,
    partId,
    noteIndex,
    event,
    pitch: note.pitch,
    frequency: getPitchFrequency(note.pitch)
  };

  switch (kind) {
    case 'strike': {
      const maximum = profile.maximumVelocity ?? MALLET_PROFILE.maximumVelocity;
      const speed = interpolate(
        profile.minimumVelocity ?? MALLET_PROFILE.minimumVelocity,
        maximum,
        velocity
      );
      event.velocity = Math.min(maximum, speed * (accent ? 1.2 : 1));
      event.position = profile.position ?? MALLET_PROFILE.position;
      // Empirical Hertzian-like input curve with velocity expressed relative to 1 m/s.
      event.force =
        (profile.forceAtOneMetrePerSecond ?? MALLET_PROFILE.forceAtOneMetrePerSecond) *
        event.velocity ** 1.2;
      event.duration =
        (profile.contactDurationAtOneMetrePerSecond ??
          MALLET_PROFILE.contactDurationAtOneMetrePerSecond) /
        event.velocity ** 0.2;
      break;
    }
    case 'hammer': {
      const maximum = profile.maximumVelocity ?? PIANO_PROFILE.maximumVelocity;
      const speed = interpolate(
        profile.minimumVelocity ?? PIANO_PROFILE.minimumVelocity,
        maximum,
        velocity
      );
      event.velocity = Math.min(maximum, speed * (accent ? 1.15 : 1));
      event.position = profile.position ?? PIANO_PROFILE.position;
      event.duration = noteDuration;
      if (articulation !== 'legato') {
        action.releaseTime = noteEnd + sustainExtension;
      }
      break;
    }
    case 'pluck': {
      const minimum = profile.minimumPluckPosition ?? PLUCK_PROFILE.minimumPluckPosition;
      const maximum = profile.maximumPluckPosition ?? PLUCK_PROFILE.maximumPluckPosition;
      event.position = accent ? minimum : interpolate(maximum, minimum, velocity);
      event.force = interpolate(
        profile.minimumForce ?? PLUCK_PROFILE.minimumForce,
        profile.maximumForce ?? PLUCK_PROFILE.maximumForce,
        velocity
      );
      if (articulation === 'staccato') {
        action.releaseTime = noteEnd;
      }
      break;
    }
    case 'bow':
      event.velocity = interpolate(
        profile.minimumVelocity ?? BOW_PROFILE.minimumVelocity,
        profile.maximumVelocity ?? BOW_PROFILE.maximumVelocity,
        velocity
      );
      event.pressure = interpolate(
        profile.minimumPressure ?? BOW_PROFILE.minimumPressure,
        profile.maximumPressure ?? BOW_PROFILE.maximumPressure,
        velocity
      );
      event.position = profile.position ?? BOW_PROFILE.position;
      event.duration = noteDuration * getGateFraction(articulation);
      action.envelope = createControlEnvelope(event.duration, event.pressure);
      action.releaseTime = noteEnd;
      break;
    case 'breath':
      event.pressure = interpolate(
        profile.minimumPressure ?? FLUTE_PROFILE.minimumPressure,
        profile.maximumPressure ?? FLUTE_PROFILE.maximumPressure,
        velocity
      );
      event.duration = noteDuration;
      action.envelope = createControlEnvelope(event.duration, event.pressure);
      action.releaseTime = noteEnd;
      break;
  }
  return action;
}

function interpolate(minimum: number, maximum: number, fraction: number): number {
  return minimum + (maximum - minimum) * fraction;
}

function getGateFraction(articulation?: Articulation): number {
  switch (articulation) {
    case 'staccato':
      return 0.5;
    case 'tenuto':
      return 1;
    case 'legato':
      return 1.05;
    default:
      return 0.9;
  }
}

function createControlEnvelope(duration: number, pressure: number): ControlEnvelope {
  // Allow 20 ms for attack and 30 ms for release, each capped at a quarter of a short note.
  const attack = Math.min(0.02, duration / 4);
  const release = Math.min(0.03, duration / 4);
  return duration > 0
    ? {times: [0, attack, duration - release, duration], values: [0, pressure, pressure, 0]}
    : {times: [0], values: [0]};
}
