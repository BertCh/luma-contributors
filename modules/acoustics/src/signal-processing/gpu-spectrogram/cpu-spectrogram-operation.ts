// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CPUAnalysisOperation,
  getCPUOperationFloat32Rows,
  validateCapacity,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {computeFrameMagnitudes} from '../spectrum';
import {
  resolveSpectrogramOperation,
  type SpectrogramOperationProps
} from './gpu-spectrogram-operation';
import {
  DEFAULT_SPECTROGRAM_ID,
  GPU_SPECTROGRAM_PARAMETER_LENGTH,
  resolveSpectrogramShape,
  validateSpectrogramParameterValues,
  type SpectrogramShape
} from './spectrogram-parameters';

/**
 * Computes frame-major float32 bins from DC through Nyquist, starting at the packed startSample
 * and zero-padding past the mono PCM signal. Bin k is k * sampleRate / frameSize Hz. Results are
 * unnormalized linear magnitudes in input units or amplitude decibels relative to unity.
 *
 * What differs from the GPU contributor:
 * - Windowing, FFT, magnitude and scaling use float64 arithmetic, with a single final rounding
 *   to float32. Near the noise floor, float32 GPU FFT errors can be magnified by the logarithm.
 * - The CPU has no 2048-sample FFT cap, GPU storage limit or GPU command budget.
 */
export function computeSpectrogramOnCPU(
  signal: Float32Array,
  parameters: Float32Array,
  options: SpectrogramShape
): Float32Array {
  const id = DEFAULT_SPECTROGRAM_ID;
  const shape = resolveSpectrogramShape(id, options, signal.length, 'cpu');
  validateCapacity(id, 'parameters.length', parameters.length, GPU_SPECTROGRAM_PARAMETER_LENGTH);
  const [decibels, floorDecibels, gain, startSample] = parameters;
  validateSpectrogramParameterValues(id, decibels, floorDecibels, gain, startSample);

  return computeFrameMagnitudes(
    signal.subarray(startSample),
    shape,
    gain,
    decibels ? floorDecibels : undefined
  );
}

/** CPU twin with the same named float32 signal, settings and magnitude ports as the GPU form. */
export class CPUSpectrogramOperation extends CPUAnalysisOperation {
  /** Declares frameCount * (frameSize / 2 + 1) packed float32 output bins. */
  constructor(input: SpectrogramOperationProps) {
    const {id, inputs, outputs, shape} = resolveSpectrogramOperation(input, 'cpu');
    super({
      id,
      inputs,
      outputs: {
        [outputs.magnitudes]: {type: 'vector', format: 'float32', length: shape.magnitudeCount}
      },
      execute({inputs: values}) {
        const signal = getCPUOperationFloat32Rows(id, values, 'signal');
        const parameters = getCPUOperationFloat32Rows(id, values, 'parameters');
        validateViewLength(id, 'signal', signal, shape.signalLength);
        return {[outputs.magnitudes]: computeSpectrogramOnCPU(signal, parameters, shape)};
      }
    });
  }
}
