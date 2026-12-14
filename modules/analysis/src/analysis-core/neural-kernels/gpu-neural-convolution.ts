// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  captureNeuralConvolutionProps,
  planNeuralConvolution,
  type GPUNeuralConvolutionBaseProps
} from './neural-convolution-parameters';
import {getNeuralConvolutionShader} from './neural-convolution-wgsl';
import {NeuralKernel} from './neural-kernel';

export type GPUNeuralConvolutionProps = GPUNeuralConvolutionBaseProps & {groups?: number};

/**
 * Grouped NCHW cross-correlation. Builds activation tiles directly from the input and padding
 * coordinates. Compile-time: shape, groups, weight layout, activation and optional view presence.
 * Per-frame: all view contents.
 */
export class GPUNeuralConvolution extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralConvolutionProps) {
    const fields = captureNeuralConvolutionProps(props);
    const {groups = 1} = captureConstructionFields(props, ['groups']);
    const id = fields.id ?? 'neural-convolution';
    const plan = planNeuralConvolution(id, fields.shape, groups);
    super(
      id,
      fields.device,
      fields.output,
      plan.outputLength,
      getNeuralConvolutionShader(id, fields, plan, 'implicit-gemm')
    );
  }
}
