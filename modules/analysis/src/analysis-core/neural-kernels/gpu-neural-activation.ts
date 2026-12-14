// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity} from '../kernels/gpu-contributor-utils';
import {
  getNeuralActivationWGSL,
  getNeuralEpilogueWGSL,
  type GPUNeuralActivationKind
} from './neural-activation-wgsl';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';

export type GPUNeuralActivationProps = GPUNeuralKernelProps & {
  rowCount: number;
  width: number;
  input: NeuralFloatView;
  activation: GPUNeuralActivationKind;
  /** Optional row-broadcast bias of length width. */
  bias?: NeuralFloatView;
  /** Optional post-activation residual [rowCount, width]. */
  residual?: NeuralFloatView;
};

/** Applies bias, activation, and residual in one pass. Shape, activation and port presence are compile-time. */
export class GPUNeuralActivation extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralActivationProps) {
    const {
      id = 'neural-activation',
      device,
      output,
      rowCount,
      width,
      input,
      activation,
      bias,
      residual
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'rowCount',
      'width',
      'input',
      'activation',
      'bias',
      'residual'
    ]);
    validateCapacity(id, 'rowCount', rowCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'width', width, 1, NEURAL_MAXIMUM_WORD_COUNT);
    const outputLength = neuralElementCount(id, 'input element count', rowCount, width);
    const bindings = [neuralBinding(id, 'input', input, 'float32', outputLength)];
    if (bias !== undefined) bindings.push(neuralBinding(id, 'bias', bias, 'float32', width));
    if (residual !== undefined)
      bindings.push(neuralBinding(id, 'residual', residual, 'float32', outputLength));
    super(id, device, output, outputLength, {
      bindings,
      invocationCount: outputLength,
      declarations: getNeuralActivationWGSL(id, activation),
      body: getNeuralEpilogueWGSL(
        Boolean(bias),
        Boolean(residual),
        'input[inputOffset + index]',
        `index % ${width}u`,
        'index'
      )
    });
  }
}
