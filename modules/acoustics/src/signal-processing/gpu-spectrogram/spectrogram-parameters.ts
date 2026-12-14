// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MAXIMUM_AUDIO_TRANSFORM_LENGTH = 2048;
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateOption,
  validatePowerOfTwo,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';

import type {WindowName} from '../spectrum';

/** Default contributor and operation ID. @internal */
export const DEFAULT_SPECTROGRAM_ID = 'gpu-spectrogram';

/** Number of float32 words in the packed per-submission parameter view. */
export const GPU_SPECTROGRAM_PARAMETER_LENGTH = 4;

// Every integer through this offset is exactly representable in the float32 parameter view.
const MAXIMUM_START_SAMPLE = 2 ** 24;
// The compiled shader addresses the packed signal and the frame-major output with uint32 indices.
const MAXIMUM_ROW_COUNT = 0xffffffff;
// The GPU addresses the two 32-bit components of each complex sample with uint32 indices.
const MAXIMUM_COMPLEX_SAMPLE_COUNT = 2 ** 31;
const SPECTROGRAM_WINDOWS = ['hann', 'rectangular', 'blackman-harris'] as const;

/** Fixed frame geometry shared by the GPU contributor, graph operations and CPU function. */
export type SpectrogramShape = {
  /** Power-of-two frame length in samples, including any zero padding. GPU range 2–2048. */
  frameSize: number;
  /** Positive integer step between frame starts, in samples, through 2^32 - 1. */
  hopSize: number;
  /**
   * Number of output frames, at least one. For the existing CPU STFT's coverage at offset zero,
   * use max(1, 1 + ceil((signalLength - frameSize) / hopSize)). Once set, this count stays fixed
   * as startSample moves, and frames beyond the signal are zero-padded.
   */
  frameCount: number;
  /** Compile-time periodic window, defaulting to Hann. The period is frameSize samples. */
  window?: WindowName;
};

/** Per-submission spectrogram settings in sample offsets, linear gain and amplitude decibels. */
export type GPUSpectrogramSettings = {
  /** 0 (default) outputs linear magnitude. 1 outputs amplitude decibels relative to unity. */
  decibels?: 0 | 1;
  /** Finite floor in amplitude decibels relative to unity, default −120 dB. */
  floorDecibels?: number;
  /** Finite nonnegative linear gain, default 1, applied before decibel conversion. */
  gain?: number;
  /** Zero-based first frame start in samples, from 0 through 2^24 (default 0). */
  startSample?: number;
};

/**
 * Packs [decibels, floorDecibels, gain, startSample] as float32 for a caller-owned
 * `GPUParameterBuffer`. Reuse a target of at least four words to avoid allocation during updates.
 */
export function getGPUSpectrogramParameterValues(
  settings: GPUSpectrogramSettings = {},
  target = new Float32Array(GPU_SPECTROGRAM_PARAMETER_LENGTH)
): Float32Array {
  const {decibels = 0, floorDecibels = -120, gain = 1, startSample = 0} = settings;
  const id = DEFAULT_SPECTROGRAM_ID;
  validateCapacity(id, 'target.length', target.length, GPU_SPECTROGRAM_PARAMETER_LENGTH);
  validateSpectrogramParameterValues(id, decibels, floorDecibels, gain, startSample);
  target[0] = decibels;
  target[1] = floorDecibels;
  target[2] = gain;
  target[3] = startSample;
  return target;
}

/** Checks the per-submission flag, floor in dB, linear gain and sample offset. @internal */
export function validateSpectrogramParameterValues(
  id: string,
  decibels: number,
  floorDecibels: number,
  gain: number,
  startSample: number
): void {
  validateCapacity(id, 'decibels', decibels, 0, 1);
  validateFiniteNumber(id, 'floorDecibels', floorDecibels);
  validateFiniteNumber(id, 'gain', gain, 0);
  validateRequirement(id, gain >= 0, 'gain must be nonnegative');
  validateCapacity(id, 'startSample', startSample, 0, MAXIMUM_START_SAMPLE);
}

/** Captures and validates indexable geometry and returns both output dimensions. @internal */
export function resolveSpectrogramShape(
  id: string,
  {frameSize, hopSize, frameCount, window = 'hann'}: SpectrogramShape,
  signalLength: number,
  execution: 'cpu' | 'gpu'
) {
  validatePowerOfTwo(
    id,
    'frameSize',
    frameSize,
    2,
    execution === 'gpu' ? MAXIMUM_AUDIO_TRANSFORM_LENGTH : undefined
  );
  validateCapacity(id, 'hopSize', hopSize, 1, MAXIMUM_ROW_COUNT);
  validateCapacity(id, 'frameCount', frameCount, 1, MAXIMUM_ROW_COUNT);
  validateCapacity(id, 'signalLength', signalLength, 0, MAXIMUM_ROW_COUNT);
  validateOption(id, 'window', window, SPECTROGRAM_WINDOWS);
  if (execution === 'gpu') {
    validateMaximumCount(
      id,
      'frameCount * frameSize',
      frameCount * frameSize,
      MAXIMUM_COMPLEX_SAMPLE_COUNT
    );
  }
  const binCount = frameSize / 2 + 1;
  const magnitudeCount = frameCount * binCount;
  validateMaximumCount(id, 'frameCount * binCount', magnitudeCount, MAXIMUM_ROW_COUNT);
  return {frameSize, hopSize, frameCount, window, binCount, magnitudeCount, signalLength};
}
