// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Playing instruction attached to an individual note. */
export type Articulation = 'normal' | 'staccato' | 'legato' | 'accent' | 'tenuto' | 'pizzicato';

/** A note expressed in musical time. */
export interface ScoreNote {
  /** Pitch as a MIDI note number. */
  pitch: number;
  /** Note onset in beats from the start of the score. */
  startBeat: number;
  /** Note length in beats. */
  durationBeats: number;
  /** Normalized note velocity from 0 to 1. */
  velocity: number;
  /** Identifier of the instrument part that plays the note. */
  voice: string;
  /** Optional playing instruction. */
  articulation?: Articulation;
}

/** Tempo starting at a given score beat. */
export interface TempoChange {
  /** Position in beats from the start of the score. */
  beat: number;
  /** Tempo in beats per minute. */
  beatsPerMinute: number;
}

/** Sequence of tempos used to map score beats to seconds. */
export interface TempoMap {
  /** Tempo changes sorted by beat, with the first change at beat zero. */
  changes: readonly TempoChange[];
}

/** The instrument assignment and notes for a single score part. */
export interface ScorePart {
  /** Identifier referenced by notes and performance actions. */
  id: string;
  /** Instrument assigned to the part. */
  instrument: string;
  /** Notes to be played by the part. */
  notes: readonly ScoreNote[];
  /** Written length in quarter-note beats, including any final rests. */
  durationBeats?: number;
}

/** Musical score with timing and instrument parts. */
export interface Score {
  /** Title of the score. */
  title: string;
  /** Optional composer credit. */
  composer?: string;
  /** Tempo changes across the score. */
  tempoMap: TempoMap;
  /** Instrument parts that make up the score. */
  parts: readonly ScorePart[];
  /** Optional time signature as [beats per measure, note-value denominator]. */
  timeSignature?: readonly [number, number];
}
