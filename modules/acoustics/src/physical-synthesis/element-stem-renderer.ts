// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {AUDIO_RENDER_QUANTUM_FRAMES} from '../signal-processing/audio-buffer-types';
import {computePeakAmplitude} from '../signal-processing/dynamics';
import type {ExcitationEvent} from './excitation';
import type {InstrumentVoice} from './instrument-voice';
import {
  type InteractionStateLayout,
  type InteractionStateOptions,
  type InteractionStateStream,
  type InteractionStateVoice,
  isInteractionStateVoice
} from './interaction-state';
import {sortExcitationEvents} from './offline-renderer';

/** One sounding element, with its own synthesis state and events in seconds. */
export interface ElementStemSource {
  /** Unique scene element identifier. */
  elementId: string;
  /** Voice dedicated to this element, with its own persistent synthesis state. */
  voice: InstrumentVoice;
  /** Initial excitations timed in seconds on the shared audio clock. */
  events?: readonly ExcitationEvent[];
  /** Captures interaction state by default for voices supporting it. */
  captureInteractionState?: boolean;
  /** Profile sampling options passed to the voice when capture is enabled. */
  interactionOptions?: InteractionStateOptions;
  /** Captures model-normalized modal coordinates separately. Defaults to false. */
  captureModalFrames?: boolean;
}

/** Render clock and chunk settings for all stems. */
export interface ElementStemRendererOptions {
  /** Audio samples per second, matching all voice sample rates. */
  sampleRate: number;
  /** Target duration in seconds, rounded up to a whole capture period after rounding to audio samples. Defaults to 1. */
  chunkSeconds?: number;
  /** Total duration in seconds, rounded to the nearest sample. Omit for unbounded rendering. */
  durationSeconds?: number;
  /** Audio samples per capture period. Defaults to 128. Use 1 for sample-by-sample capture. */
  framePeriodFrames?: number;
}

/** A mono element stem and any state captured from its voice on the same audio clock. */
export interface ElementStem {
  /** Scene element identifier. */
  elementId: string;
  /** Standalone mono samples in the voice's output units. */
  audio: Float32Array;
  /** Interaction rows in the layout's units, with startTime in seconds at the end of the first period. */
  interaction: InteractionStateStream | null;
  /** Standalone row-major modal coordinates in the voice's model normalization. */
  modalFrames: Float32Array | null;
  /** Peak absolute sample amplitude in the chunk, in the voice's output units. */
  peakAmplitude: number;
}

/** A transferable chunk of aligned element stems on a shared clock. */
export interface ElementStemChunk {
  /** Audio start time in seconds. */
  startTime: number;
  /** Audio samples per second. */
  sampleRate: number;
  /** Audio samples per capture period. */
  framePeriodFrames: number;
  /** Number of complete capture periods ending in this chunk. */
  frameCount: number;
  /** Element stems in constructor input order. */
  stems: ElementStem[];
}

interface ScheduledSource {
  voice: InstrumentVoice;
  interactionVoice: InteractionStateVoice | null;
  modalRow: Float32Array | null;
  events: ExcitationEvent[];
  eventIndex: number;
}

/**
 * Renders independent voices ahead on a shared sample clock. Each capture row describes
 * the end of its period, before excitations scheduled for the sample on that boundary.
 * The split points match ChunkedRenderer. Voices that change state at render-block
 * boundaries can produce slightly different samples under the renderOffline block schedule.
 */
export class ElementStemRenderer {
  /** Layouts keyed by element ID for voices with interaction capture enabled. */
  readonly layouts: ReadonlyMap<string, InteractionStateLayout>;

  private readonly sampleRate: number;
  private readonly framePeriodFrames: number;
  private readonly chunkFrames: number;
  private readonly endFrame: number;
  private readonly sources = new Map<string, ScheduledSource>();
  private frame = 0;

  /** Sets the render clock without resetting any voice, and schedules initial events in seconds. */
  constructor(sources: readonly ElementStemSource[], options: ElementStemRendererOptions) {
    const {
      sampleRate,
      chunkSeconds = 1,
      durationSeconds,
      framePeriodFrames = AUDIO_RENDER_QUANTUM_FRAMES
    } = options;
    if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
      throw new RangeError('ElementStemRenderer requires a positive finite sample rate');
    }
    if (!(Number.isSafeInteger(framePeriodFrames) && framePeriodFrames >= 1)) {
      throw new RangeError('ElementStemRenderer framePeriodFrames must be a positive integer');
    }
    const targetChunkFrames = Math.round(chunkSeconds * sampleRate);
    const chunkFrames =
      Math.max(1, Math.ceil(targetChunkFrames / framePeriodFrames)) * framePeriodFrames;
    if (!(chunkSeconds > 0 && Number.isSafeInteger(chunkFrames))) {
      throw new RangeError(
        'ElementStemRenderer chunkSeconds must give a positive finite chunk length'
      );
    }
    const endFrame =
      durationSeconds === undefined ? Infinity : Math.round(durationSeconds * sampleRate);
    if (
      durationSeconds !== undefined &&
      !(durationSeconds >= 0 && Number.isSafeInteger(endFrame))
    ) {
      throw new RangeError('ElementStemRenderer durationSeconds must be finite and non-negative');
    }
    this.sampleRate = sampleRate;
    this.framePeriodFrames = framePeriodFrames;
    this.chunkFrames = chunkFrames;
    this.endFrame = endFrame;
    const layouts = new Map<string, InteractionStateLayout>();
    this.layouts = layouts;

    const voices = new Set<InstrumentVoice>();
    for (const source of sources) {
      const {elementId, voice, captureModalFrames, captureInteractionState, interactionOptions} =
        source;
      if (this.sources.has(elementId)) {
        throw new Error(`ElementStemRenderer duplicate elementId "${elementId}"`);
      }
      if (voices.has(voice)) {
        throw new Error(`ElementStemRenderer element "${elementId}" must have its own voice`);
      }
      if (voice.sampleRate !== sampleRate) {
        throw new RangeError(
          `ElementStemRenderer sample rate must match the voice for "${elementId}"`
        );
      }
      voices.add(voice);
      const interactionVoice =
        captureInteractionState !== false && isInteractionStateVoice(voice) ? voice : null;
      if (interactionVoice) {
        layouts.set(elementId, interactionVoice.enableInteractionState(interactionOptions));
      }
      this.sources.set(elementId, {
        voice,
        interactionVoice,
        modalRow: captureModalFrames ? new Float32Array(voice.modeCount) : null,
        events: [],
        eventIndex: 0
      });
      if (source.events) {
        this.addEvents(elementId, source.events);
      }
    }
  }

  /** Audio rendered so far, in seconds. */
  get renderedSeconds(): number {
    return this.frame / this.sampleRate;
  }

  /** Whether the requested duration has finished rendering. */
  get isFinished(): boolean {
    return this.frame >= this.endFrame;
  }

  /**
   * Queues events for one element at their nearest sample. Past events are applied in
   * chronological order before that element's first sample in the next chunk.
   */
  addEvents(elementId: string, events: readonly ExcitationEvent[]): void {
    const source = this.sources.get(elementId);
    if (!source) {
      throw new Error(`ElementStemRenderer unknown elementId "${elementId}"`);
    }
    for (const event of events) {
      if (!Number.isFinite(event.time)) {
        throw new RangeError('ElementStemRenderer event times must be finite seconds');
      }
    }
    source.events = sortExcitationEvents([...source.events.slice(source.eventIndex), ...events]);
    source.eventIndex = 0;
  }

  /** Renders aligned audio and rows up to the next chunk boundary, or returns null at the end. */
  renderNextChunk(): ElementStemChunk | null {
    if (this.isFinished) {
      return null;
    }
    const {sampleRate, framePeriodFrames} = this;
    const chunkStart = this.frame;
    const chunkEnd = Math.min(chunkStart + this.chunkFrames, this.endFrame);
    const frameCount = Math.floor((chunkEnd - chunkStart) / framePeriodFrames);
    const chunk: ElementStemChunk = {
      startTime: chunkStart / sampleRate,
      sampleRate,
      framePeriodFrames,
      frameCount,
      stems: []
    };
    for (const [elementId, source] of this.sources) {
      const stem = createElementStem(
        elementId,
        chunkStart,
        chunkEnd - chunkStart,
        chunk,
        this.layouts.get(elementId),
        source.modalRow?.length
      );
      this.renderStem(source, stem, chunkStart, chunkEnd);
      stem.peakAmplitude = computePeakAmplitude([stem.audio]);
      chunk.stems.push(stem);
    }
    this.frame = chunkEnd;
    return chunk;
  }

  private renderStem(
    source: ScheduledSource,
    stem: ElementStem,
    chunkStart: number,
    chunkEnd: number
  ): void {
    const {sampleRate, framePeriodFrames} = this;
    const {voice, interactionVoice, modalRow, events} = source;
    const {audio, interaction, modalFrames} = stem;
    let frame = chunkStart;
    let captureFrame = chunkStart + framePeriodFrames;
    let rowIndex = 0;
    let eventIndex = source.eventIndex;
    while (frame < chunkEnd) {
      let event = events[eventIndex];
      while (event && Math.round(event.time * sampleRate) <= frame) {
        voice.excite(event);
        event = events[++eventIndex];
      }
      const nextEventFrame = event ? Math.round(event.time * sampleRate) : Infinity;
      const blockEnd = Math.min(chunkEnd, captureFrame, nextEventFrame);
      voice.renderBlock(audio, frame - chunkStart, blockEnd - frame);
      frame = blockEnd;
      if (frame === captureFrame) {
        if (interactionVoice && interaction) {
          interactionVoice.writeInteractionState(
            interaction.frames,
            rowIndex * interaction.layout.frameLength
          );
        }
        if (modalFrames && modalRow) {
          voice.getModalAmplitudes(modalRow);
          modalFrames.set(modalRow, rowIndex * modalRow.length);
        }
        rowIndex++;
        captureFrame += framePeriodFrames;
      }
    }
    if (eventIndex === events.length) {
      events.length = 0;
      eventIndex = 0;
    }
    source.eventIndex = eventIndex;
  }
}

/**
 * Lists the unique audio and frame buffers for Worker transfer. Layout metadata stays with
 * the renderer for later chunks and is copied by structured clone.
 */
export function collectElementStemTransferables(chunk: ElementStemChunk): ArrayBuffer[] {
  const buffers = new Set<ArrayBuffer>();
  for (const stem of chunk.stems) {
    for (const buffer of [
      stem.audio.buffer,
      stem.interaction?.frames.buffer,
      stem.modalFrames?.buffer
    ]) {
      if (buffer instanceof ArrayBuffer) {
        buffers.add(buffer);
      }
    }
  }
  return [...buffers];
}

/** Renders a duration in seconds into a single chunk, including empty stems for a zero-sample render. */
export function renderElementStemsOffline(
  sources: readonly ElementStemSource[],
  durationSeconds: number,
  options: Omit<ElementStemRendererOptions, 'chunkSeconds' | 'durationSeconds'>
): ElementStemChunk {
  const renderer = new ElementStemRenderer(sources, {
    ...options,
    durationSeconds,
    chunkSeconds: durationSeconds > 0 && Number.isFinite(durationSeconds) ? durationSeconds : 1
  });
  const chunk = renderer.renderNextChunk();
  if (chunk) {
    return chunk;
  }
  const {sampleRate, framePeriodFrames = AUDIO_RENDER_QUANTUM_FRAMES} = options;
  const empty = {startTime: 0, sampleRate, framePeriodFrames, frameCount: 0};
  return {
    ...empty,
    stems: sources.map(({elementId, captureModalFrames, voice}) =>
      createElementStem(
        elementId,
        0,
        0,
        empty,
        renderer.layouts.get(elementId),
        captureModalFrames ? voice.modeCount : undefined
      )
    )
  };
}

function createElementStem(
  elementId: string,
  chunkStart: number,
  sampleCount: number,
  chunk: Omit<ElementStemChunk, 'stems'>,
  layout: InteractionStateLayout | undefined,
  modeCount: number | undefined
): ElementStem {
  const {sampleRate, framePeriodFrames, frameCount} = chunk;
  return {
    elementId,
    audio: new Float32Array(sampleCount),
    interaction: layout
      ? {
          layout,
          sampleRate,
          framePeriodFrames,
          startTime: (chunkStart + framePeriodFrames) / sampleRate,
          frameCount,
          frames: new Float32Array(frameCount * layout.frameLength)
        }
      : null,
    modalFrames: modeCount === undefined ? null : new Float32Array(frameCount * modeCount),
    peakAmplitude: 0
  };
}
