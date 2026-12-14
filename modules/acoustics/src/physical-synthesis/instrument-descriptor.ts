// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialName, MaterialProperties} from '../modal-analysis/materials';
import type {InstrumentVoice} from './instrument-voice';
import {
  type MarimbaBarOptions,
  type PercussionInstrumentOptions,
  createMarimbaBar,
  createTimpani,
  createTubularBell
} from './percussion-instruments';
import {
  type BowedInstrumentOptions,
  type CelloStringName,
  type ViolinStringName,
  createCelloString,
  createViolinString
} from './bowed-instruments';
import type {ClarinetVoiceOptions} from './clarinet-voice';
import type {FluteVoiceOptions} from './flute-voice';
import {type PianoNoteOptions, createPianoNote} from './piano-instruments';
import {createHarpString} from './string-instruments';
import {createClarinet, createFlute} from './wind-instruments';
import type {StringPhysicalProperties} from './string-physics';
import type {WaveguideStringOptions} from './waveguide-string';

type HarpPhysicalProperties = Partial<StringPhysicalProperties> & {length: number};
type NoteDescriptor<Kind extends string> = {instrument: Kind; note: number};

/**
 * Plain JSON instrument settings with MIDI notes and physical dimensions in SI units. The render
 * rate belongs to the worker or audio context, in samples per second.
 */
export type InstrumentDescriptor =
  | (Omit<MarimbaBarOptions, 'sampleRate'> & {
      instrument: 'marimba-bar';
      /** MIDI note, defaulting to middle C. */
      note?: number;
      /** Explicit length in metres, taking precedence over a MIDI note. */
      lengthMeters?: number;
      /** Material preset or structural properties in SI units. */
      material?: MaterialName | MaterialProperties;
    })
  | (Omit<PercussionInstrumentOptions, 'sampleRate'> &
      (NoteDescriptor<'tubular-bell'> | NoteDescriptor<'timpani'>))
  | (Omit<WaveguideStringOptions, 'sampleRate'> & {instrument: 'harp-string'} & (
        | {note: number; physical?: undefined}
        | {note?: undefined; physical: HarpPhysicalProperties}
      ))
  | (Omit<BowedInstrumentOptions, 'sampleRate'> & {
      instrument: 'violin-string';
      /** MIDI note, or an open string name. */
      note: number | ViolinStringName;
    })
  | (Omit<BowedInstrumentOptions, 'sampleRate'> & {
      instrument: 'cello-string';
      /** MIDI note, or an open string name. */
      note: number | CelloStringName;
    })
  | (Omit<PianoNoteOptions, 'sampleRate'> & NoteDescriptor<'piano-note'>)
  | (Omit<ClarinetVoiceOptions, 'sampleRate'> & NoteDescriptor<'clarinet'>)
  | (Omit<FluteVoiceOptions, 'sampleRate'> & NoteDescriptor<'flute'>);

/** All instrument descriptor kinds, in declaration order. */
export const INSTRUMENT_KINDS = Object.freeze([
  'marimba-bar',
  'tubular-bell',
  'timpani',
  'harp-string',
  'violin-string',
  'cello-string',
  'piano-note',
  'clarinet',
  'flute'
] as const satisfies readonly InstrumentDescriptor['instrument'][]);

/** Constructs a fresh voice from JSON settings at the given rate in samples per second. */
export function createInstrumentVoice(
  descriptor: InstrumentDescriptor,
  sampleRate: number
): InstrumentVoice {
  if (!(sampleRate > 0) || !Number.isFinite(sampleRate)) {
    throw new RangeError('createInstrumentVoice sampleRate must be positive and finite');
  }
  switch (descriptor.instrument) {
    case 'marimba-bar':
      return createMarimbaBar(
        descriptor.lengthMeters === undefined
          ? (descriptor.note ?? 60)
          : {lengthMeters: descriptor.lengthMeters},
        descriptor.material,
        {...descriptor, sampleRate}
      ).voice;
    case 'tubular-bell':
      return createTubularBell(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'timpani':
      return createTimpani(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'harp-string':
      return createHarpString(descriptor.physical ?? descriptor.note, {...descriptor, sampleRate})
        .voice;
    case 'violin-string':
      return createViolinString(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'cello-string':
      return createCelloString(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'piano-note':
      return createPianoNote(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'clarinet':
      return createClarinet(descriptor.note, {...descriptor, sampleRate}).voice;
    case 'flute':
      return createFlute(descriptor.note, {...descriptor, sampleRate}).voice;
    default:
      throw new Error(
        `Unknown instrument kind: ${(descriptor as InstrumentDescriptor).instrument}`
      );
  }
}
