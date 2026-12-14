// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity} from '../kernels/gpu-contributor-utils';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';
import {GET_NAN_WGSL} from '../kernels/wgsl-common';
import {getNeuralRotaryShader, type GPUNeuralRotaryTable} from './neural-rotary-wgsl';

export type GPUNeuralRotaryEmbeddingProps = GPUNeuralKernelProps & {
  sequenceCount: number;
  positionCount: number;
  width: number;
  /** Single uint32 position offset, packed by getGPUNeuralRotaryParameterValues. Defaults to zero. */
  parameters?: GraphDataView<'uint32'>;
  /** Packed [sequenceCount, positionCount, width]. */
  input: NeuralFloatView;
  rotary: GPUNeuralRotaryTable;
};

/**
 * Rotates an even prefix of each row with caller-provided sine and cosine tables.
 * Compile-time: tensor shape, pairing and prefix width. Out-of-range position offsets invalidate the output.
 * Per-frame: all view contents.
 */
export class GPUNeuralRotaryEmbedding extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralRotaryEmbeddingProps) {
    const {
      id = 'neural-rotary-embedding',
      device,
      output,
      sequenceCount,
      positionCount,
      width,
      parameters,
      input,
      rotary
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'sequenceCount',
      'positionCount',
      'width',
      'parameters',
      'input',
      'rotary'
    ]);
    validateCapacity(id, 'sequenceCount', sequenceCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'positionCount', positionCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'width', width, 1, NEURAL_MAXIMUM_WORD_COUNT);
    const outputLength = neuralElementCount(
      id,
      'input element count',
      sequenceCount,
      positionCount,
      width
    );
    const rotation = getNeuralRotaryShader(id, rotary, width, {
      input: positionCount
    });
    super(id, device, output, outputLength, {
      bindings: [
        neuralBinding(id, 'input', input, 'float32', outputLength),
        ...rotation.bindings,
        ...(parameters === undefined
          ? []
          : [neuralBinding(id, 'parameters', parameters, 'uint32', 1)])
      ],
      invocationCount: outputLength,
      declarations: GET_NAN_WGSL + rotation.declarations,
      body: `
  let row = index / ${width}u;
  let offset = ${parameters === undefined ? '0u' : 'parameters[parametersOffset]'};
  if (offset > ${rotation.positionCount - positionCount}u) {
    values[valuesOffset + index] = getNaN();
    return;
  }
  let position = row % ${positionCount}u + offset;
  values[valuesOffset + index] = rotate_input(row * ${width}u, index % ${width}u, position);
`
    });
  }
}
