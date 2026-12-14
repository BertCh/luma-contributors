// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '@luma-contributors/analysis/analysis-core';
import {GPUSpectrogram} from './gpu-spectrogram';
import {
  DEFAULT_SPECTROGRAM_ID,
  resolveSpectrogramShape,
  type SpectrogramShape
} from './spectrogram-parameters';

/** Shared operation props with named, packed float32 graph values. */
export type SpectrogramOperationProps = SpectrogramShape & {
  /** Unique operation ID. Defaults to 'gpu-spectrogram'. */
  id?: string;
  /** Name of the mono PCM input value, with one float32 per sample. */
  signal: string;
  /** Declared length of signal in samples, including any samples before startSample. */
  signalLength: number;
  /** Name of the packed per-submission settings value from getGPUSpectrogramParameterValues. */
  parameters: string;
  /** Named result value, with frame-major linear or amplitude-decibel bins. */
  output: {magnitudes: string};
};

/** Captures and validates shared graph names and frame geometry. @internal */
export function resolveSpectrogramOperation(
  input: SpectrogramOperationProps,
  execution: 'cpu' | 'gpu'
) {
  const {id = DEFAULT_SPECTROGRAM_ID, signal, parameters, output, signalLength} = input;
  const inputs = {signal, parameters};
  const outputs = {magnitudes: output?.magnitudes};
  const shape = resolveSpectrogramShape(id, input, signalLength, execution);
  validateOperationGraphNames(id, inputs, outputs);
  return {id, inputs, outputs, shape};
}

/** Lowers a one-sided spectrogram to GPUSpectrogram using named graph values. */
export class GPUSpectrogramOperation extends GPUContributorOperation {
  /** Declares frameCount * (frameSize / 2 + 1) packed float32 output bins. */
  constructor(input: SpectrogramOperationProps) {
    const {id, inputs, outputs, shape} = resolveSpectrogramOperation(input, 'gpu');
    super({
      id,
      inputs,
      outputs: {
        magnitudes: {value: outputs.magnitudes, format: 'float32', length: shape.magnitudeCount}
      },
      createContributor: getView =>
        new GPUSpectrogram({
          id,
          ...shape,
          signal: getView('signal', 'float32'),
          parameters: getView('parameters', 'float32'),
          output: {magnitudes: getView<'float32'>('magnitudes')}
        })
    });
  }
}
