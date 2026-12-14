// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {A4_FREQUENCY, A4_MIDI_NOTE} from './performance-action';
import type {Articulation, Score, ScoreNote, TempoMap} from './score-types';
import {createTempoMap} from './tempo-map';

const PITCH_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
// All supported durations, including double dots and triplets, are exact in these units.
const UNITS_PER_BEAT = 96;
const TOKEN_PATTERN = /\[[^\]]*\][^\s|~]*|[^\s|~]+|[|~]/g;
const NOTE_PATTERN =
  /^(r|[A-G](?:#{1,2}|b{1,2})?-?\d+|\[[^\]]+\])\/(1|2|4|8|16|32)(\.{0,2})(t?)((?:![a-z]+|@(?:\d+(?:\.\d*)?|\.\d+)){0,2})$/;
const ARTICULATIONS = new Set(['normal', 'staccato', 'legato', 'accent', 'tenuto', 'pizzicato']);

/** Options for authoring one voice in scientific-pitch notation. */
export interface VoiceNotationOptions {
  /** Identifier assigned to the resulting notes. */
  voice: string;
  /** Expected quarter-note beats per bar. Omit to disable bar length checks. */
  beatsPerMeasure?: number;
  /** Expected quarter-note beats in the first bar when shorter than a full bar. */
  pickupBeats?: number;
  /** Normalized velocity from 0 to 1 for notes without a velocity suffix. Defaults to 0.8. */
  defaultVelocity?: number;
  /** Quarter-note beat of the first token. Defaults to zero. */
  startBeat?: number;
}

type ScorePartInput = Pick<Score['parts'][number], 'id' | 'instrument'> &
  ({notation: string; notes?: never} | {notes: readonly ScoreNote[]; notation?: never});

/** Score metadata, tempo, and parts to assemble into a playable score. */
export type ScoreAuthoringOptions = {
  /** Human-readable title. */
  title: string;
  /** Optional composer credit. */
  composer?: string;
  /** Optional meter as [beats per measure, note-value denominator]. */
  timeSignature?: Score['timeSignature'];
  /** Instrument assignments with either voice notation or explicit notes in quarter-note beats. */
  parts: readonly ScorePartInput[];
} & (
  | {
      /** Tempo changes in quarter-note beats and beats per minute. */
      tempoMap: TempoMap;
      /** Constant tempo is supplied through the map. */
      beatsPerMinute?: never;
    }
  | {
      /** Single tempo in quarter-note beats per minute. */
      beatsPerMinute: number;
      /** Tempo is supplied through beatsPerMinute. */
      tempoMap?: never;
    }
);

/** Parses a scientific pitch name, including double sharps and flats, to an integer MIDI note (0–127). */
export function parsePitchName(name: string): number {
  const match = /^([A-G])(#{1,2}|b{1,2})?(-?\d+)$/.exec(name);
  if (!match) {
    throw new RangeError(`Invalid pitch name "${name}"`);
  }
  const accidental = match[2] ?? '';
  const alteration = accidental.startsWith('b') ? -accidental.length : accidental.length;
  const pitch = (Number(match[3]) + 1) * 12 + PITCH_NAMES.indexOf(match[1]) + alteration;
  if (!Number.isInteger(pitch) || pitch < 0 || pitch > 127) {
    throw new RangeError(`Pitch "${name}" is outside MIDI range 0–127`);
  }
  return pitch;
}

/** Formats an integer MIDI note (0–127) as a scientific pitch name using sharps. */
export function formatPitchName(midiNote: number): string {
  if (!Number.isInteger(midiNote) || midiNote < 0 || midiNote > 127) {
    throw new RangeError('midiNote must be an integer from 0 to 127');
  }
  return `${PITCH_NAMES[midiNote % 12]}${Math.floor(midiNote / 12) - 1}`;
}

/** Converts a MIDI pitch, including fractional semitones, to a 12-TET target frequency in hertz. */
export function getPitchFrequency(midiNote: number, referenceFrequency = A4_FREQUENCY): number {
  return referenceFrequency * 2 ** ((midiNote - A4_MIDI_NOTE) / 12);
}

/**
 * Parses quarter-note beat notation into notes, expanding chords and joining ties.
 * A score may have a final bar line. Reported token indices start at zero, including ties and bar lines.
 */
export function parseVoiceNotation(text: string, options: VoiceNotationOptions): ScoreNote[] {
  return readVoiceNotation(text, options).notes;
}

function readVoiceNotation(
  text: string,
  options: VoiceNotationOptions
): {notes: ScoreNote[]; durationBeats: number} {
  const {voice, beatsPerMeasure, pickupBeats, defaultVelocity = 0.8, startBeat = 0} = options;
  const invalidMeasure =
    beatsPerMeasure !== undefined && !(Number.isFinite(beatsPerMeasure) && beatsPerMeasure > 0);
  const invalidPickup =
    pickupBeats !== undefined &&
    (beatsPerMeasure === undefined || !(pickupBeats > 0 && pickupBeats < beatsPerMeasure));
  if (invalidMeasure || invalidPickup) {
    throw new RangeError(
      'beatsPerMeasure must be positive and pickupBeats must be shorter than the first full bar'
    );
  }
  if (!Number.isFinite(startBeat) || !isVelocity(defaultVelocity)) {
    throw new RangeError('startBeat must be finite and defaultVelocity must be between 0 and 1');
  }

  const tokens = text.match(TOKEN_PATTERN) ?? [];
  const notes: ScoreNote[] = [];
  let elapsedUnits = 0;
  let barStartUnits = 0;
  let barNumber = 1;
  let previousNotes: ScoreNote[] = [];
  let tieIndex: number | undefined;
  let lastEventIndex = -1;

  function checkBar(index: number): void {
    const expected = barNumber === 1 ? (pickupBeats ?? beatsPerMeasure) : beatsPerMeasure;
    const actual = (elapsedUnits - barStartUnits) / UNITS_PER_BEAT;
    // Allows 1e-10 beats of round-off in caller-supplied meter values.
    if (expected !== undefined && Math.abs(actual - expected) > 1e-10) {
      throw notationError(
        tokens[index],
        index,
        `bar ${barNumber} has ${actual} beats; expected ${expected}`
      );
    }
  }

  for (const [index, token] of tokens.entries()) {
    if (token === '|') {
      checkBar(index);
      barNumber++;
      barStartUnits = elapsedUnits;
      continue;
    }
    if (token === '~') {
      if (tieIndex !== undefined || previousNotes.length === 0 || index !== lastEventIndex + 1) {
        throw notationError(token, index, 'a tie must follow a pitched note or chord');
      }
      tieIndex = index;
      continue;
    }

    const match = NOTE_PATTERN.exec(token);
    if (!match) {
      throw notationError(token, index, 'invalid note, rest, chord, duration or suffix');
    }
    const [, spelling, denominator, dots, triplet, suffix] = match;
    const durationUnits =
      (UNITS_PER_BEAT * 4 * (2 - 2 ** -dots.length) * (triplet ? 2 : 3)) /
      (3 * Number(denominator));
    const pitches = readPitches(spelling, token, index);
    const {velocity, articulation} = readSuffix(suffix, token, index, defaultVelocity);

    if (tieIndex !== undefined) {
      if (
        pitches.length !== previousNotes.length ||
        previousNotes.some(note => !pitches.includes(note.pitch))
      ) {
        throw notationError(token, index, 'tied notes must have the same pitches');
      }
      for (const note of previousNotes) {
        note.durationBeats += durationUnits / UNITS_PER_BEAT;
      }
      tieIndex = undefined;
    } else {
      previousNotes = pitches.map(pitch => ({
        pitch,
        startBeat: startBeat + elapsedUnits / UNITS_PER_BEAT,
        durationBeats: durationUnits / UNITS_PER_BEAT,
        velocity,
        voice,
        ...(articulation === undefined ? {} : {articulation})
      }));
      notes.push(...previousNotes);
    }
    elapsedUnits += durationUnits;
    lastEventIndex = index;
  }

  if (tieIndex !== undefined) {
    throw notationError(tokens[tieIndex], tieIndex, 'missing note after tie');
  }
  if (lastEventIndex >= 0 && tokens.at(-1) !== '|') {
    checkBar(lastEventIndex);
  }
  return {notes, durationBeats: elapsedUnits / UNITS_PER_BEAT};
}

/** Creates a score from notation parts or pre-authored notes, with a map or constant tempo. */
export function createScore(options: ScoreAuthoringOptions): Score {
  const {title, composer, timeSignature, tempoMap, beatsPerMinute, parts} = options;
  const beatsPerMeasure = timeSignature ? (timeSignature[0] * 4) / timeSignature[1] : undefined;
  return {
    title,
    ...(composer === undefined ? {} : {composer}),
    ...(timeSignature === undefined ? {} : {timeSignature}),
    tempoMap: tempoMap ?? createTempoMap([{beat: 0, beatsPerMinute}]),
    parts: parts.map(({id, instrument, notes, notation}) => {
      if (notes !== undefined) {
        return {id, instrument, notes};
      }
      const meter = notation.includes('|') ? beatsPerMeasure : undefined;
      return {id, instrument, ...readVoiceNotation(notation, {voice: id, beatsPerMeasure: meter})};
    })
  };
}

function isVelocity(velocity: number): boolean {
  return Number.isFinite(velocity) && velocity >= 0 && velocity <= 1;
}

function notationError(token: string, index: number, message: string): Error {
  return new Error(`Token "${token}" at index ${index}: ${message}`);
}

function readPitches(spelling: string, token: string, index: number): number[] {
  if (spelling === 'r') {
    return [];
  }
  try {
    const pitches = spelling.startsWith('[')
      ? spelling.slice(1, -1).trim().split(/\s+/).map(parsePitchName)
      : [parsePitchName(spelling)];
    if (new Set(pitches).size !== pitches.length) {
      throw new Error('a chord must contain distinct pitches');
    }
    return pitches;
  } catch (error) {
    throw notationError(token, index, (error as Error).message);
  }
}

function readSuffix(
  suffix: string,
  token: string,
  index: number,
  defaultVelocity: number
): {
  velocity: number;
  articulation?: Articulation;
} {
  const articulations = [...suffix.matchAll(/!([a-z]+)/g)];
  const velocities = [...suffix.matchAll(/@([\d.]+)/g)];
  const articulation = articulations[0]?.[1];
  const velocity = velocities.length ? Number(velocities[0][1]) : defaultVelocity;
  if (
    articulations.length > 1 ||
    (articulation !== undefined && !ARTICULATIONS.has(articulation))
  ) {
    throw notationError(token, index, 'invalid or repeated articulation');
  }
  if (velocities.length > 1 || !isVelocity(velocity)) {
    throw notationError(token, index, 'velocity must be specified once and be between 0 and 1');
  }
  return {velocity, articulation: articulation as Articulation | undefined};
}
