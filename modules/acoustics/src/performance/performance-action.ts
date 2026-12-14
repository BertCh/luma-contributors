// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from '../physical-synthesis/excitation';

/** Piecewise-linear attack, sustain and release controls for a bow or breath. */
export interface ControlEnvelope {
  /** Breakpoint times in seconds after excitation onset. */
  times: readonly number[];
  /** Control value at each breakpoint, in newtons for bow force or pascals for breath pressure. */
  values: readonly number[];
}

/** A physical excitation scheduled for a note in an instrument part. */
export interface PerformanceAction {
  /** Scheduled onset in seconds on the audio clock. */
  time: number;
  /** Identifier of the instrument part receiving the excitation. */
  partId: string;
  /** Zero-based index of the note within the part. */
  noteIndex: number;
  /** Physical input to apply to the instrument. */
  event: ExcitationEvent;
  /** Time in seconds on the audio clock for ending a bow or breath excitation, or applying damping. */
  releaseTime?: number;
  /** Target pitch as a MIDI note number. */
  pitch?: number;
  /** Equal-tempered target frequency in hertz. */
  frequency?: number;
  /** Zero-based voice slot in the part's instrument pool. */
  voiceIndex?: number;
  /** Bow force or breath pressure over the excursion, including attack and release. */
  envelope?: ControlEnvelope;
  /** Audio-clock seconds at which the release tail ends or the voice is reassigned. */
  soundingUntil?: number;
}

/** A4 reference pitch in hertz. */
export const A4_FREQUENCY = 440;

/** MIDI note number for A4. */
export const A4_MIDI_NOTE = 69;
