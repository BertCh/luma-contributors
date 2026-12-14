// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Effect, EffectContext, PreRenderOptions, Viewport} from '@deck.gl/core';
import type {CommandEncoder, Device} from '@luma.gl/core/api';

/** Per-frame inputs the effect hands to the active mode. */
export type EncodedFrame = {
  /** Deck viewport used for this frame. */
  viewport: Viewport;
  /** Monotonic wall-clock time in seconds (`performance.now() / 1000`). */
  timeSeconds: number;
  /** Seconds since the previous encoded frame, clamped to `[0, 0.25]`. */
  deltaSeconds: number;
  /** Number of frames encoded since the mode was set. */
  frameIndex: number;
};

/** The part of a mode or scene instance the deck effect needs. */
export type EncodableInstance = {
  encode: (commandEncoder: CommandEncoder, frame: EncodedFrame) => void;
};

/** CPU-side frame statistics published by {@link SpatialAnalysisDeckEffect}. */
export type SpatialAnalysisEffectStats = {
  /** Frames encoded for the active mode. */
  frameCount: number;
  /** Smoothed frames per second. */
  framesPerSecond: number;
  /** CPU milliseconds spent in the mode's `encode` (parameter writes plus graph encoding). */
  encodeMilliseconds: number;
};

/**
 * Encodes the active mode's compiled graphs into Deck's own frame encoder before layers draw.
 *
 * Deck remains the sole owner of queue submission, so compute and the layers that read its outputs
 * land in one command buffer per frame with no CPU synchronization in between.
 */
export class SpatialAnalysisDeckEffect implements Effect {
  readonly id = 'spatial-analysis-effect';
  readonly props = {};
  readonly useInPicking = false;
  readonly order = 0;
  private device: Device | null = null;
  private mode: EncodableInstance | null = null;
  private frameIndex = 0;
  private previousTime = 0;
  private smoothedFramesPerSecond = 0;
  private lastEncodeMilliseconds = 0;
  private latestViewport: Viewport | null = null;
  private readonly onError: (error: Error) => void;

  constructor(onError: (error: Error) => void) {
    this.onError = onError;
  }

  /** Switches the encoded mode. `null` stops encoding. */
  setMode(mode: EncodableInstance | null): void {
    this.mode = mode;
    this.frameIndex = 0;
    this.previousTime = 0;
  }

  /** Latest Deck viewport seen in `preRender`. */
  get viewport(): Viewport | null {
    return this.latestViewport;
  }

  /** Current CPU-side frame statistics. */
  get stats(): SpatialAnalysisEffectStats {
    return {
      frameCount: this.frameIndex,
      framesPerSecond: this.smoothedFramesPerSecond,
      encodeMilliseconds: this.lastEncodeMilliseconds
    };
  }

  setup({device}: EffectContext): void {
    this.device = device;
  }

  preRender(options: PreRenderOptions): void {
    const viewport = options.viewports[0];
    if (!this.device || !viewport || options.isPicking || options.pass !== 'screen') return;
    this.latestViewport = viewport;
    const mode = this.mode;
    if (!mode) return;
    const now = performance.now() / 1000;
    const deltaSeconds =
      this.previousTime > 0 ? Math.min(0.25, Math.max(0, now - this.previousTime)) : 0;
    if (deltaSeconds > 0) {
      const framesPerSecond = 1 / deltaSeconds;
      this.smoothedFramesPerSecond =
        this.smoothedFramesPerSecond === 0
          ? framesPerSecond
          : this.smoothedFramesPerSecond * 0.9 + framesPerSecond * 0.1;
    }
    this.previousTime = now;
    const start = performance.now();
    try {
      mode.encode(this.device.commandEncoder, {
        viewport,
        timeSeconds: now,
        deltaSeconds,
        frameIndex: this.frameIndex
      });
    } catch (error) {
      this.mode = null;
      this.onError(error instanceof Error ? error : new Error(String(error)));
      return;
    }
    this.lastEncodeMilliseconds = performance.now() - start;
    this.frameIndex++;
  }

  cleanup(): void {
    this.device = null;
    this.mode = null;
  }
}
