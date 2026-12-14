// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Score, ScoreNote, ScorePart} from './score-types';
import {createTempoMap} from './tempo-map';

const HEADER_CHUNK = 0x4d546864; // MThd
const TRACK_CHUNK = 0x4d54726b; // MTrk
const DEFAULT_MICROSECONDS_PER_QUARTER_NOTE = 500_000;

/** One MIDI tempo change in the file's tick-based timebase. */
export interface MidiTempoChange {
  /** Absolute tick from the beginning of the track. */
  tick: number;
  /** Tempo in microseconds per quarter note. */
  microsecondsPerQuarterNote: number;
}

/** Identity and program for one populated track/channel pair. */
export interface MidiPartInfo {
  /** Zero-based track index. */
  trackIndex: number;
  /** Zero-based MIDI channel (0–15). */
  channel: number;
  /** Zero-based program (0–127) in effect at the first note-on, when supplied by the file. */
  program?: number;
  /** Optional track name from MIDI meta event FF 03. */
  trackName?: string;
}

/** Controls the conversion from a Standard MIDI File to a score. */
export interface MidiParseOptions {
  /** Extends released notes through CC 64 sustain. Defaults to true. */
  applySustainPedal?: boolean;
  /** Overrides the first track's name or the default score title. */
  title?: string;
  /** Resolves the score instrument for a populated part. Defaults to piano. */
  instrumentForPart?: (info: MidiPartInfo) => string;
}

/** A parsed score together with its original MIDI timebase and track metadata. */
export interface MidiParseResult {
  /** Score measured in quarter-note beats. */
  score: Score;
  /** Standard MIDI File format. */
  format: 0 | 1;
  /** MIDI pulses (ticks) per quarter note. */
  ticksPerQuarterNote: number;
  /** Explicit tempo events, sorted by absolute tick and in file order at the same tick. */
  tempoChangesInTicks: MidiTempoChange[];
  /** Track names in file order. Unnamed tracks have an empty string. */
  trackNames: string[];
  /** Recoverable note-pairing diagnostics, with the corresponding byte offsets. */
  warnings: string[];
}

interface TickNote {
  pitch: number;
  startTick: number;
  endTick: number;
  velocity: number;
}

interface TrackChannel {
  notes: TickNote[];
  active: Map<number, TickNote[]>;
  sustained: Map<number, TickNote[]>;
  sustainDown: boolean;
  program?: number;
  firstNoteProgram?: number;
}

interface TickTimeSignature {
  tick: number;
  signature: NonNullable<Score['timeSignature']>;
}

interface MidiTrack {
  name?: string;
  channels: Map<number, TrackChannel>;
  tempos: MidiTempoChange[];
  signatures: TickTimeSignature[];
}

/** Parses PPQ-based Standard MIDI File formats 0 and 1 into a score and MIDI metadata. */
export function parseMidiFile(
  bytes: Uint8Array | ArrayBuffer,
  options: MidiParseOptions = {}
): MidiParseResult {
  const reader = new MidiReader(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
  if (reader.readWord(4) !== HEADER_CHUNK) {
    throw midiError('Expected MThd header', 0);
  }
  const headerLength = reader.readWord(4);
  if (headerLength < 6) {
    throw midiError('MThd length must be at least six bytes', 4);
  }
  const headerEnd = reader.getEnd(headerLength);
  const format = reader.readWord(2);
  if (format !== 0 && format !== 1) {
    throw midiError(`MIDI format ${format} is unsupported`, 8);
  }
  const trackCount = reader.readWord(2);
  if (trackCount === 0 || (format === 0 && trackCount !== 1)) {
    throw midiError('Invalid MIDI track count for this format', 10);
  }
  const ticksPerQuarterNote = reader.readWord(2);
  if (ticksPerQuarterNote >= 0x8000) {
    throw midiError('SMPTE time division is unsupported; expected PPQ', 12);
  }
  if (ticksPerQuarterNote === 0) {
    throw midiError('PPQ time division must be positive', 12);
  }
  reader.offset = headerEnd;

  const tracks: MidiTrack[] = [];
  const warnings: string[] = [];
  while (reader.offset < reader.limit) {
    const chunkOffset = reader.offset;
    const chunkType = reader.readWord(4);
    const chunkLength = reader.readWord(4);
    const chunkEnd = reader.getEnd(chunkLength);
    if (chunkType === TRACK_CHUNK) {
      if (tracks.length === trackCount) {
        throw midiError('More MTrk chunks than declared in MThd', chunkOffset);
      }
      const trackReader = new MidiReader(reader.bytes, reader.offset, chunkEnd);
      tracks.push(readTrack(trackReader, options.applySustainPedal ?? true, warnings));
    }
    reader.offset = chunkEnd;
  }
  if (tracks.length !== trackCount) {
    throw midiError('Fewer MTrk chunks than declared in MThd', reader.offset);
  }

  const tempoChangesInTicks = tracks.flatMap(track => track.tempos).sort(compareTicks);
  const tempoMap = createTempoMap([
    {beat: 0, beatsPerMinute: 120},
    ...tempoChangesInTicks.map(({tick, microsecondsPerQuarterNote}) => ({
      beat: tick / ticksPerQuarterNote,
      beatsPerMinute: 60_000_000 / microsecondsPerQuarterNote
    }))
  ]);
  const timeSignature = tracks.flatMap(track => track.signatures).sort(compareTicks)[0]?.signature;
  const trackNames = tracks.map(track => track.name ?? '');
  const parts = tracks.flatMap((track, trackIndex) =>
    [...track.channels]
      .sort(([left], [right]) => left - right)
      .flatMap(([channel, state]) =>
        state.notes.length
          ? [createMidiPart(track, trackIndex, channel, state, ticksPerQuarterNote, options)]
          : []
      )
  );

  return {
    format,
    ticksPerQuarterNote,
    tempoChangesInTicks,
    trackNames,
    warnings,
    score: {
      title: options.title ?? (trackNames[0] || 'Untitled MIDI'),
      tempoMap,
      parts,
      ...(timeSignature === undefined ? {} : {timeSignature})
    }
  };
}

/**
 * Converts absolute MIDI ticks to seconds, integrating the tempo segments in tick space.
 * Uses 500,000 microseconds per quarter note until the first change. Negative ticks use the beat-zero tempo.
 */
export function convertTicksToSeconds(
  ticks: number,
  ticksPerQuarterNote: number,
  tempoChangesInTicks: readonly MidiTempoChange[]
): number {
  if (
    !Number.isFinite(ticks) ||
    !Number.isInteger(ticksPerQuarterNote) ||
    ticksPerQuarterNote < 1 ||
    ticksPerQuarterNote > 0x7fff
  ) {
    throw new RangeError(
      'ticks must be finite and ticksPerQuarterNote must be an integer from 1 to 32767'
    );
  }
  let previousTick = 0;
  let tempo = DEFAULT_MICROSECONDS_PER_QUARTER_NOTE;
  let microseconds = 0;
  const changes = [...tempoChangesInTicks].sort(compareTicks);
  for (const change of changes) {
    if (
      !Number.isSafeInteger(change.tick) ||
      change.tick < 0 ||
      !Number.isFinite(change.microsecondsPerQuarterNote) ||
      change.microsecondsPerQuarterNote <= 0
    ) {
      throw new RangeError(
        'MIDI tempo changes require nonnegative integer ticks and positive finite microsecondsPerQuarterNote'
      );
    }
    if (change.tick > Math.max(0, ticks)) {
      continue;
    }
    microseconds += ((change.tick - previousTick) / ticksPerQuarterNote) * tempo;
    previousTick = change.tick;
    tempo = change.microsecondsPerQuarterNote;
  }
  return (microseconds + ((ticks - previousTick) / ticksPerQuarterNote) * tempo) / 1_000_000;
}

function compareTicks(left: {tick: number}, right: {tick: number}): number {
  return left.tick - right.tick;
}

function createMidiPart(
  track: MidiTrack,
  trackIndex: number,
  channel: number,
  state: TrackChannel,
  ticksPerQuarterNote: number,
  {instrumentForPart}: MidiParseOptions
): ScorePart {
  const id = `track${trackIndex}-channel${channel}`;
  const info: MidiPartInfo = {trackIndex, channel};
  if (track.name !== undefined) {
    info.trackName = track.name;
  }
  if (state.firstNoteProgram !== undefined) {
    info.program = state.firstNoteProgram;
  }
  const notes: ScoreNote[] = state.notes.map(note => ({
    pitch: note.pitch,
    startBeat: note.startTick / ticksPerQuarterNote,
    durationBeats: (note.endTick - note.startTick) / ticksPerQuarterNote,
    velocity: note.velocity / 127,
    voice: id
  }));
  return {id, instrument: instrumentForPart?.(info) ?? 'piano', notes};
}

function readTrack(reader: MidiReader, applySustain: boolean, warnings: string[]): MidiTrack {
  const track: MidiTrack = {channels: new Map(), tempos: [], signatures: []};
  let tick = 0;
  let runningStatus: number | undefined;
  while (reader.offset < reader.limit) {
    const deltaOffset = reader.offset;
    tick += reader.readVariableLength();
    if (!Number.isSafeInteger(tick)) {
      throw midiError('Track tick exceeds the safe integer range', deltaOffset);
    }
    const eventOffset = reader.offset;
    let status = reader.readWord(1);
    if (status < 0x80) {
      if (runningStatus === undefined) {
        throw midiError('Data byte encountered without running status', eventOffset);
      }
      reader.offset--;
      status = runningStatus;
    }
    if (status < 0xf0) {
      runningStatus = status;
      readChannelEvent(reader, track, status, tick, applySustain, eventOffset, warnings);
      continue;
    }
    runningStatus = undefined;
    if (status === 0xf0 || status === 0xf7) {
      const length = reader.readVariableLength();
      reader.offset = reader.getEnd(length);
    } else if (status === 0xff) {
      if (readMetaEvent(reader, track, tick)) {
        if (reader.offset !== reader.limit) {
          throw midiError('Unexpected data after end of track', reader.offset);
        }
        finishTrack(track, tick, eventOffset, warnings);
        return track;
      }
    } else {
      throw midiError(`Unsupported MIDI status 0x${status.toString(16)}`, eventOffset);
    }
  }
  throw midiError('Missing end-of-track meta event', reader.offset);
}

function readMetaEvent(reader: MidiReader, track: MidiTrack, tick: number): boolean {
  const type = reader.readDataByte();
  const length = reader.readVariableLength();
  const payloadOffset = reader.offset;
  const payloadEnd = reader.getEnd(length);
  switch (type) {
    case 0x03: {
      // SMF text is conventionally ASCII. Preserve extended single-byte characters.
      let name = '';
      for (let offset = payloadOffset; offset < payloadEnd; offset++) {
        name += String.fromCharCode(reader.bytes[offset]);
      }
      track.name ??= name;
      break;
    }
    case 0x2f:
      if (length !== 0) {
        throw midiError('End-of-track length must be zero', payloadOffset);
      }
      return true;
    case 0x51: {
      if (length !== 3) {
        throw midiError('Tempo meta event must contain three bytes', payloadOffset);
      }
      const microsecondsPerQuarterNote = reader.readWord(3);
      if (microsecondsPerQuarterNote === 0) {
        throw midiError('Tempo must be positive', payloadOffset);
      }
      track.tempos.push({tick, microsecondsPerQuarterNote});
      break;
    }
    case 0x58:
      if (
        length !== 4 ||
        reader.bytes[payloadOffset] === 0 ||
        reader.bytes[payloadOffset + 1] > 52
      ) {
        throw midiError('Invalid time signature meta event', payloadOffset);
      }
      track.signatures.push({
        tick,
        signature: [reader.bytes[payloadOffset], 2 ** reader.bytes[payloadOffset + 1]]
      });
      break;
    default:
      break;
  }
  reader.offset = payloadEnd;
  return false;
}

function readChannelEvent(
  reader: MidiReader,
  track: MidiTrack,
  status: number,
  tick: number,
  applySustain: boolean,
  eventOffset: number,
  warnings: string[]
): void {
  const command = status & 0xf0;
  const channel = status & 0x0f;
  const first = reader.readDataByte();
  const second = command === 0xc0 || command === 0xd0 ? 0 : reader.readDataByte();
  if (command !== 0x80 && command !== 0x90 && command !== 0xb0 && command !== 0xc0) {
    return;
  }
  let state = track.channels.get(channel);
  if (!state) {
    state = {notes: [], active: new Map(), sustained: new Map(), sustainDown: false};
    track.channels.set(channel, state);
  }
  if (command === 0xc0) {
    state.program = first;
  } else if (command === 0xb0) {
    if (applySustain && first === 64) {
      state.sustainDown = second >= 64;
      if (!state.sustainDown) {
        for (const pitch of state.sustained.keys()) {
          releaseSustainedNotes(state, pitch, tick);
        }
      }
    }
  } else if (command === 0x90 && second !== 0) {
    releaseSustainedNotes(state, first, tick);
    const note = {pitch: first, startTick: tick, endTick: tick, velocity: second};
    if (state.notes.length === 0) {
      state.firstNoteProgram = state.program;
    }
    state.notes.push(note);
    addNoteToQueue(state.active, note);
  } else {
    const active = state.active.get(first);
    const note = active?.shift();
    if (active?.length === 0) {
      state.active.delete(first);
    }
    if (!note) {
      warnings.push(`Unmatched note-off for pitch ${first} at byte offset ${eventOffset}`);
    } else if (state.sustainDown) {
      addNoteToQueue(state.sustained, note);
    } else {
      note.endTick = tick;
    }
  }
}

function addNoteToQueue(queue: Map<number, TickNote[]>, note: TickNote): void {
  const notes = queue.get(note.pitch);
  if (notes) {
    notes.push(note);
  } else {
    queue.set(note.pitch, [note]);
  }
}

function releaseSustainedNotes(state: TrackChannel, pitch: number, tick: number): void {
  const notes = state.sustained.get(pitch);
  if (notes) {
    for (const note of notes) {
      note.endTick = tick;
    }
    state.sustained.delete(pitch);
  }
}

function finishTrack(
  track: MidiTrack,
  tick: number,
  eventOffset: number,
  warnings: string[]
): void {
  for (const state of track.channels.values()) {
    for (const pitch of state.sustained.keys()) {
      releaseSustainedNotes(state, pitch, tick);
    }
    for (const active of state.active.values()) {
      for (const note of active) {
        note.endTick = tick;
        warnings.push(`Unreleased pitch ${note.pitch} closed at byte offset ${eventOffset}`);
      }
    }
  }
}

function midiError(message: string, offset: number): Error {
  return new Error(`${message} at byte offset ${offset}`);
}

class MidiReader {
  constructor(
    readonly bytes: Uint8Array,
    public offset = 0,
    readonly limit = bytes.length
  ) {}

  getEnd(length: number): number {
    if (length > this.limit - this.offset) {
      throw midiError('Truncated MIDI data', this.offset);
    }
    return this.offset + length;
  }

  readWord(length: number): number {
    const end = this.getEnd(length);
    let value = 0;
    while (this.offset < end) {
      value = value * 256 + this.bytes[this.offset++];
    }
    return value;
  }

  readDataByte(): number {
    const value = this.readWord(1);
    if (value >= 0x80) {
      throw midiError('Expected a MIDI data byte', this.offset - 1);
    }
    return value;
  }

  readVariableLength(): number {
    const start = this.offset;
    let value = 0;
    for (let index = 0; index < 4; index++) {
      const byte = this.readWord(1);
      value = value * 128 + (byte & 0x7f);
      if (byte < 0x80) {
        return value;
      }
    }
    throw midiError('Variable-length quantity exceeds four bytes', start);
  }
}
