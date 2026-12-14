// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  captureNeuralConvolutionProps,
  DEPTHWISE_GROUPS,
  planNeuralConvolution,
  type GPUNeuralConvolutionBaseProps
} from './neural-convolution-parameters';
import {getNeuralConvolutionShader} from './neural-convolution-wgsl';
import {NeuralKernel} from './neural-kernel';

export type GPUNeuralDepthwiseConvolutionProps = GPUNeuralConvolutionBaseProps;

/**
 * Direct NCHW depthwise cross-correlation. outputChannels must be a multiple of inputChannels.
 * Compile-time: shape, weight layout, activation and optional view presence.
 * Per-frame: all view contents.
 */
export class GPUNeuralDepthwiseConvolution extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralDepthwiseConvolutionProps) {
    const fields = captureNeuralConvolutionProps(props);
    const id = fields.id ?? 'neural-depthwise-convolution';
    const plan = planNeuralConvolution(id, fields.shape, DEPTHWISE_GROUPS);
    super(
      id,
      fields.device,
      fields.output,
      plan.outputLength,
      getNeuralConvolutionShader(id, fields, plan, 'depthwise')
    );
  }
}
