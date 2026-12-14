---
title: Signal processing
description: Compute spectra and spectrograms, estimate pitch, filter audio, and encode or decode WAV.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Signal processing

Import from `@luma-contributors/acoustics/signal-processing`. Use this family to inspect sampled
signals, process audio blocks, or prepare audio for playback. Samples are linear amplitudes and
the sample rate is in samples per second.

## Choose an API

| Task | API |
| --- | --- |
| Transform a block | `createFourierTransformPlan`, `computeFourierTransform`, and `computeInverseFourierTransform` for complex input. The corresponding real transform functions retain only the nonnegative-frequency bins. |
| Inspect a spectrum or time series of spectra | `computeMagnitudeSpectrum`, `computeShortTimeFourierTransform`, `createWindow`, and `convertMagnitudeToDecibels`. |
| Find pitches or spectral peaks | `findSpectralPeaks` for magnitude-ranked peaks, `estimateFundamentalFrequency` for a fundamental, `estimatePartialFrequency` for a peak near a known frequency, and `convertFrequencyRatioToCents` for pitch error. |
| Convolve a signal with a kernel | `convolveSignals` for a complete array or `OverlapAddConvolver` for block processing. |
| Filter a signal | `designBiquadFilter`, `designOnePoleLowpass`, and the corresponding state and processing functions. `filterOctaveBand` and `splitOctaveBands` apply zero-phase octave isolation to whole signals. |
| Prepare audio samples | `computePeakAmplitude`, `normalizePeak`, and `applyPeakLimiter`; `encodeWave` and `decodeWave` for PCM16 or float32 WAV. |

```ts
import {
  computeMagnitudeSpectrum,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '@luma-contributors/acoustics/signal-processing';

const sampleRate = 48000;
const signal = Float32Array.from({length: 4096}, (_, sampleIndex) =>
  Math.sin((2 * Math.PI * 440 * sampleIndex) / sampleRate)
);
const spectrum = computeMagnitudeSpectrum(signal, {sampleRate, window: 'hann'});
const fundamental = estimateFundamentalFrequency(signal, sampleRate);
const partial = estimatePartialFrequency(signal, sampleRate, 440, {searchCents: 50});
```

## Octave filtering

`filterOctaveBand` and `splitOctaveBands` default to a zero-phase,
amplitude-complementary synthesis bank. Their band outputs sum to the input.
Pass `{mode: 'analysis'}` to use a zero-phase filter with the magnitude of a
sixth-order Butterworth prototype mapped onto the octave edges. This is the bank
used by room metrics. It suppresses leakage between octave centers and returns
silence for centers at or above Nyquist.

## Spectral model and accuracy

A radix-2 FFT separates a block into sinusoidal components. A real transform retains DC through
Nyquist, with spacing `sampleRate / fftSize` Hz. The inverse scales by the transform length.
An STFT windows successive, possibly overlapping frames and arranges their magnitudes in
frame-major order. A Hann or Blackman–Harris window reduces leakage from tones between bins at
the cost of widening peaks. The reported FFT magnitudes are unnormalized. Amplitude dB use
`20 * log10(magnitude)` relative to unity, with a floor for quiet bins.

- The complex FFT spec checks a direct DFT, Parseval's energy identity to a relative error below
  `1e-12`, and an inverse round-trip maximum component error below `1e-12` on its cases.
  [fourier-transform.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/signal-processing/fourier-transform.node.spec.ts)
- A bin-centered unit sine with a periodic Hann window has peak magnitude `fftSize / 4`. The
  spectrum spec asserts that result to 12 decimal places. The peak-picking spec resolves two
  off-bin sine peaks within 0.05 FFT bins and estimates the frequency and amplitude of its
  off-bin unit sine within 0.01 cent and 1%, respectively.
  [spectrum.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/signal-processing/spectrum.node.spec.ts),
  [peak-picking.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/signal-processing/peak-picking.node.spec.ts)

Pitch estimates depend on the signal duration, content, and search range. The fundamental
estimator may return `NaN` for silence or signals without a reliable pitch. `estimatePartialFrequency`
finds a Hann-windowed peak within `searchCents` of a positive frequency below Nyquist. It returns
frequency in Hz and a linear magnitude scaled to the amplitude of an isolated sine away from
DC and Nyquist. Octave filtering uses the complete array, including edge padding. Use a causal
biquad or one-pole filter when you need persistent state across audio blocks.

## `GPUSpectrogram`

Use the contributor for batches of one-sided spectra whose samples already live in a
`GPUCommandGraph`. It windows and zero-pads mono frames, runs a batched float32 FFT, and writes
linear magnitudes or amplitude dB. Frame `frameIndex` starts at
`startSample + frameIndex * hopSize`, and bin `binIndex` represents
`binIndex * sampleRate / frameSize` Hz. Track the sample rate separately.

| Prop or port | Contract |
| --- | --- |
| `id` | Optional graph-unique contributor ID. Defaults to `'gpu-spectrogram'`. |
| `frameSize`, `hopSize`, `frameCount`, `window` | Fixed geometry. The window is periodic and defaults to `'hann'`. Alternatives are `'rectangular'` and `'blackman-harris'`. |
| `signal`, `signalLength` | Packed float32 mono input. `signalLength` defaults to the view length and must match it if supplied. |
| `parameters` | Packed float32 settings from `getGPUSpectrogramParameterValues`, in order `[decibels, floorDecibels, gain, startSample]`. |
| `output.magnitudes` | Separate packed float32 result with `frameCount * (frameSize / 2 + 1)` rows. Index by `frameIndex * binCount + binIndex`. |

The parameters default to linear magnitudes, a −120 dB floor, unit gain, and a zero sample
offset. The packer requires space for `GPU_SPECTROGRAM_PARAMETER_LENGTH` (4) floats. Gain is
finite and nonnegative, the floor is finite, `decibels` is 0 or 1, and `startSample` is an
integer through `MAXIMUM_START_SAMPLE` (`2 ** 24`). `frameSize` is a power of two from 2
through `GPU_FFT1D_MAX_LENGTH` (2,048). `MAXIMUM_ROW_COUNT` (`2 ** 32 - 1`) bounds
`hopSize`, `frameCount`, `signalLength`, and the output row count. The hop and frame count
are positive. `MAXIMUM_COMPLEX_SAMPLE_COUNT` (`2 ** 31`) also bounds
`frameCount * frameSize` on the GPU. The gather and magnitude passes each require three
storage bindings. Graph command, buffer binding, and FFT device limits can lower the usable
sizes. Update the signal and parameter contents between submissions on the same compiled graph.

### Operation and CPU twin

`GPUSpectrogramOperation` and `CPUSpectrogramOperation` accept the same
`SpectrogramOperationProps`. Use graph value names for `signal`, `parameters`, and
`output.magnitudes`, and declare `signalLength`. Choose the CPU class in a logical
`GPUGraph` or call its array function directly.

```ts
import {
  computeSpectrogramOnCPU,
  getGPUSpectrogramParameterValues
} from '@luma-contributors/acoustics/signal-processing';

const signal = Float32Array.of(1, 0, 0, 0);
const magnitudes = computeSpectrogramOnCPU(signal, getGPUSpectrogramParameterValues(), {
  frameSize: 4,
  hopSize: 2,
  frameCount: 1,
  window: 'rectangular'
});
```

The CPU twin computes in float64 and rounds the result to float32. It supports FFT lengths
above the GPU cap. For the headless test cases, the GPU's maximum linear magnitude error is
below `1e-4 * maximumReferenceMagnitude + 1e-6`. In dB the bound is 0.01 dB more than
20 dB above the floor and 0.1 dB for quieter bins.
[gpu-spectrogram.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/signal-processing/gpu-spectrogram.spec.ts)
