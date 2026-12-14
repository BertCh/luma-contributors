// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Default audio sample rate in samples per second. */
export const DEFAULT_SAMPLE_RATE = 48000;

/** Number of frames in a standard audio render quantum. */
export const AUDIO_RENDER_QUANTUM_FRAMES = 128;

/** One channel of floating-point PCM amplitudes, one sample per frame. */
export type AudioChannelData = Float32Array;

/** Planar floating-point PCM data at a shared sample rate. */
export interface AudioBufferData {
  /** Sample rate in samples per second per channel. */
  sampleRate: number;
  /** Channel arrays in playback order, with the same frame count in every channel. */
  channels: Float32Array[];
}

/** WAV sample encoding, signed 16-bit PCM or 32-bit floating point. */
export type WaveSampleFormat = 'pcm16' | 'float32';
