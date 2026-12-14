// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';
import type {InstrumentVoice} from './instrument-voice';

declare const performance: {now(): number} | undefined;

/** Largest block rendered between event boundaries; matches the Web Audio render quantum. */
const OFFLINE_BLOCK_FRAMES = 128;

/** Returns events sorted by time without mutating the caller's array. */
export function sortExcitationEvents(events: readonly ExcitationEvent[]): ExcitationEvent[] {
  return [...events].sort((first, second) => first.time - second.time);
}

/**
 * Renders a voice offline into a new mono buffer. Events are applied sample-accurately: each
 * event's `time` is rounded to the nearest frame and the voice is excited before that frame renders.
 * The voice is not reset first, so callers can continue rendering a voice that already holds state.
 */
export function renderOffline(
  voice: InstrumentVoice,
  events: readonly ExcitationEvent[],
  durationSeconds: number,
  sampleRate: number
): Float32Array {
  if (sampleRate !== voice.sampleRate) {
    throw new Error(
      `renderOffline sample rate ${sampleRate} does not match the voice sample rate ${voice.sampleRate}`
    );
  }
  if (!(durationSeconds >= 0) || !Number.isFinite(durationSeconds)) {
    throw new Error(`renderOffline duration must be a finite non-negative number of seconds`);
  }
  const frameCount = Math.round(durationSeconds * sampleRate);
  const output = new Float32Array(frameCount);
  const sortedEvents = sortExcitationEvents(events);
  let eventIndex = 0;
  let frame = 0;
  while (frame < frameCount) {
    while (
      eventIndex < sortedEvents.length &&
      Math.round(sortedEvents[eventIndex].time * sampleRate) <= frame
    ) {
      voice.excite(sortedEvents[eventIndex]);
      eventIndex++;
    }
    let blockEnd = Math.min(frame + OFFLINE_BLOCK_FRAMES, frameCount);
    if (eventIndex < sortedEvents.length) {
      const nextEventFrame = Math.round(sortedEvents[eventIndex].time * sampleRate);
      blockEnd = Math.min(blockEnd, Math.max(nextEventFrame, frame + 1));
    }
    voice.renderBlock(output, frame, blockEnd - frame);
    frame = blockEnd;
  }
  return output;
}

/** Sampling options for the modal displacement stream. */
export interface ModalFrameOptions {
  /** Audio samples per modal frame. Takes precedence over animationFrameRate. Defaults to 128. */
  framePeriodFrames?: number;
  /** Requested modal frames per second, rounded to the nearest whole audio sample period. */
  animationFrameRate?: number;
}

/** Settings for rendering transferable chunks of audio and modal displacements. */
export interface ChunkedRendererOptions extends ModalFrameOptions {
  /** Audio samples per second, matching the voice's sample rate. */
  sampleRate: number;
  /** Target chunk length in seconds, rounded up to a whole modal period. Defaults to 1. */
  chunkSeconds?: number;
  /** Total audio duration in seconds. If omitted, rendering can continue indefinitely. */
  durationSeconds?: number;
}

/** A chunk of mono audio and displacement samples on the shared render timeline. */
export interface RenderedChunk {
  /** Start of this chunk in seconds. */
  startTime: number;
  /** Mono audio samples in a standalone transferable array. */
  audio: Float32Array;
  /** Standalone transferable array of row-major displacement coordinates, one row per modal frame. */
  modalFrames: Float32Array;
  /** Number of complete modal periods ending in this chunk. */
  frameCount: number;
}

/** A complete mono render with regularly sampled modal coordinates for animation. */
export interface RenderedModalAudio extends Omit<RenderedChunk, 'startTime'> {
  /** Number of displacement coordinates per row. */
  modeCount: number;
  /** Exact modal sampling rate in frames per second. */
  animationFrameRate: number;
}

/**
 * Renders audio offline without resetting the voice. Modal rows are sampled at the end of each
 * complete period, before any excitation on that boundary. Consumers can interpolate between rows
 * at times `(row + 1) / animationFrameRate` in seconds.
 */
export function renderOfflineWithModalFrames(
  voice: InstrumentVoice,
  events: readonly ExcitationEvent[],
  durationSeconds: number,
  sampleRate: number,
  options: ModalFrameOptions = {}
): RenderedModalAudio {
  const renderer = new ChunkedRenderer(voice, events, {
    ...options,
    sampleRate,
    chunkSeconds: durationSeconds || 1,
    durationSeconds
  });
  const chunk = renderer.renderNextChunk();
  return {
    audio: chunk?.audio ?? new Float32Array(0),
    modalFrames: chunk?.modalFrames ?? new Float32Array(0),
    frameCount: chunk?.frameCount ?? 0,
    modeCount: voice.modeCount,
    animationFrameRate: renderer.animationFrameRate
  };
}

/** Renders a persistent voice ahead of playback in a Worker, in chunks aligned to the modal grid. */
export class ChunkedRenderer {
  /** Exact modal sampling rate in frames per second. */
  readonly animationFrameRate: number;
  /** Period between consecutive modal samples, in audio frames. */
  readonly framePeriodFrames: number;

  private readonly sampleRate: number;
  private readonly chunkFrames: number;
  private readonly endFrame: number;
  private readonly modalRow: Float32Array;
  private pendingEvents: ExcitationEvent[] = [];
  private eventIndex = 0;
  private frame = 0;

  /** Sets the render clock and schedules initial excitations, whose times are in seconds. */
  constructor(
    private readonly voice: InstrumentVoice,
    events: readonly ExcitationEvent[],
    options: ChunkedRendererOptions
  ) {
    const {sampleRate, chunkSeconds = 1, durationSeconds} = options;
    if (!(sampleRate > 0) || !Number.isFinite(sampleRate) || sampleRate !== voice.sampleRate) {
      throw new RangeError('ChunkedRenderer requires a positive sample rate matching the voice');
    }
    this.sampleRate = sampleRate;
    this.framePeriodFrames = resolveFramePeriod(sampleRate, options);
    this.animationFrameRate = sampleRate / this.framePeriodFrames;
    const targetChunkFrames = Math.round(chunkSeconds * sampleRate);
    const chunkFrames =
      Math.max(1, Math.ceil(targetChunkFrames / this.framePeriodFrames)) * this.framePeriodFrames;
    if (!(chunkSeconds > 0) || !Number.isSafeInteger(chunkFrames)) {
      throw new RangeError('ChunkedRenderer chunkSeconds must give a positive finite chunk length');
    }
    this.chunkFrames = chunkFrames;
    this.endFrame = Infinity;
    if (durationSeconds !== undefined) {
      this.endFrame = Math.round(durationSeconds * sampleRate);
      if (!(durationSeconds >= 0) || !Number.isSafeInteger(this.endFrame)) {
        throw new RangeError('ChunkedRenderer durationSeconds must be finite and non-negative');
      }
    }
    this.modalRow = new Float32Array(voice.modeCount);
    this.addEvents(events);
  }

  /** Elapsed render time in seconds. */
  get renderedSeconds(): number {
    return this.frame / this.sampleRate;
  }

  /** Whether the requested total duration has been rendered. */
  get isFinished(): boolean {
    return this.frame >= this.endFrame;
  }

  /**
   * Schedules events at their nearest audio frame. Events earlier than renderedSeconds are
   * applied before the first sample of the next chunk, in chronological order.
   */
  addEvents(events: readonly ExcitationEvent[]): void {
    for (const event of events) {
      if (!Number.isFinite(event.time)) {
        throw new RangeError('ChunkedRenderer event times must be finite seconds');
      }
    }
    this.pendingEvents = sortExcitationEvents([
      ...this.pendingEvents.slice(this.eventIndex),
      ...events
    ]);
    this.eventIndex = 0;
  }

  /** Renders up to the next chunk boundary, or returns null after the requested duration. */
  renderNextChunk(): RenderedChunk | null {
    if (this.isFinished) {
      return null;
    }
    const {voice, framePeriodFrames, modalRow, pendingEvents, sampleRate} = this;
    const chunkStart = this.frame;
    const chunkEnd = Math.min(chunkStart + this.chunkFrames, this.endFrame);
    const frameCount = Math.floor((chunkEnd - chunkStart) / framePeriodFrames);
    const audio = new Float32Array(chunkEnd - chunkStart);
    const modalFrames = new Float32Array(frameCount * voice.modeCount);
    let modalFrame = chunkStart + framePeriodFrames;
    let rowOffset = 0;
    while (this.frame < chunkEnd) {
      let event = pendingEvents[this.eventIndex];
      while (event && Math.round(event.time * sampleRate) <= this.frame) {
        voice.excite(event);
        event = pendingEvents[++this.eventIndex];
      }
      const nextEventFrame = event ? Math.round(event.time * sampleRate) : Infinity;
      const blockEnd = Math.min(chunkEnd, modalFrame, nextEventFrame);
      voice.renderBlock(audio, this.frame - chunkStart, blockEnd - this.frame);
      this.frame = blockEnd;
      if (blockEnd === modalFrame) {
        voice.getModalAmplitudes(modalRow);
        modalFrames.set(modalRow, rowOffset);
        rowOffset += voice.modeCount;
        modalFrame += framePeriodFrames;
      }
    }
    if (this.eventIndex === pendingEvents.length) {
      pendingEvents.length = 0;
      this.eventIndex = 0;
    }
    return {startTime: chunkStart / sampleRate, audio, modalFrames, frameCount};
  }
}

/** Measures seconds of mono audio rendered per elapsed second, without resetting the voice. */
export function measureRenderSpeed(
  voice: InstrumentVoice,
  events: readonly ExcitationEvent[],
  durationSeconds: number,
  sampleRate: number
): number {
  const clock = typeof performance === 'undefined' ? Date : performance;
  const start = clock.now();
  const audio = renderOffline(voice, events, durationSeconds, sampleRate);
  const elapsedSeconds = (clock.now() - start) / 1000;
  return audio.length === 0 ? 0 : audio.length / sampleRate / elapsedSeconds;
}

function resolveFramePeriod(sampleRate: number, options: ModalFrameOptions): number {
  const {framePeriodFrames, animationFrameRate} = options;
  if (framePeriodFrames === undefined && animationFrameRate !== undefined) {
    if (!(animationFrameRate > 0) || !Number.isFinite(animationFrameRate)) {
      throw new RangeError('ChunkedRenderer animationFrameRate must be positive and finite');
    }
  }
  const period =
    framePeriodFrames ??
    (animationFrameRate === undefined
      ? OFFLINE_BLOCK_FRAMES
      : Math.max(1, Math.round(sampleRate / animationFrameRate)));
  if (!Number.isSafeInteger(period) || period < 1) {
    throw new RangeError('ChunkedRenderer framePeriodFrames must be a positive integer');
  }
  return period;
}
