// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {AUDIO_RENDER_QUANTUM_FRAMES, DEFAULT_SAMPLE_RATE} from './audio-buffer-types';
export type {AudioBufferData, AudioChannelData, WaveSampleFormat} from './audio-buffer-types';
export {convolveSignals, OverlapAddConvolver} from './convolution';
export {applyPeakLimiter, computePeakAmplitude, normalizePeak} from './dynamics';
export type {PeakLimiterOptions} from './dynamics';
export {
  computeBiquadMagnitudeResponse,
  createBiquadState,
  createOnePoleState,
  designBiquadFilter,
  designOnePoleLowpass,
  processBiquadBlock,
  processBiquadSample,
  processOnePoleBlock,
  processOnePoleSample,
  resetBiquadState
} from './filters';
export type {
  BiquadCoefficients,
  BiquadFilterOptions,
  BiquadFilterType,
  BiquadState,
  OnePoleCoefficients,
  OnePoleState
} from './filters';
export {
  computeFourierTransform,
  computeInverseFourierTransform,
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createFourierTransformPlan,
  createRealFourierTransformPlan,
  getNextPowerOfTwo,
  isPowerOfTwo
} from './fourier-transform';
export type {FourierTransformPlan, RealFourierTransformPlan} from './fourier-transform';
export {
  filterOctaveBand,
  OCTAVE_BAND_CENTER_FREQUENCIES,
  splitOctaveBands
} from './octave-band-filter';
export {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency,
  findSpectralPeaks,
  interpolateParabolicPeak
} from './peak-picking';
export type {
  FundamentalFrequencyOptions,
  PartialFrequencyOptions,
  SpectralPeak,
  SpectralPeakOptions
} from './peak-picking';
export {
  computeMagnitudeSpectrum,
  computeShortTimeFourierTransform,
  convertMagnitudeToDecibels,
  createWindow
} from './spectrum';
export type {
  MagnitudeSpectrum,
  MagnitudeSpectrumOptions,
  ShortTimeFourierTransformOptions,
  Spectrogram,
  WindowName
} from './spectrum';
export {decodeWave, encodeWave} from './wave-encoding';
export * from './gpu-spectrogram/index';
