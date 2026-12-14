// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  captureNeuralConvolutionProps,
  planNeuralConvolution,
  type GPUNeuralConvolutionBaseProps
} from './neural-convolution-parameters';
import {getNeuralConvolutionShader} from './neural-convolution-wgsl';
import {NeuralKernel, type NeuralFloatView} from './neural-kernel';

export type GPUNeuralDeformableConvolutionProps = GPUNeuralConvolutionBaseProps & {
  groups?: number;
  /** Independent of weight groups. Must divide inputChannels. */
  offsetGroups?: number;
  /** [batch, offset group, kernel tap, (y,x), outputHeight, outputWidth], in pixels. */
  offsets: NeuralFloatView;
  /** [batch, offset group, kernel tap, outputHeight, outputWidth]. Supplied multipliers. */
  modulation?: NeuralFloatView;
};

/**
 * Deformable convolution v2. Bilinear samples use zero extension and optional modulation.
 * Compile-time: shape, weight and offset groups, weight layout, activation and view presence.
 * Per-frame: all view contents, including the offsets and modulation.
 */
export class GPUNeuralDeformableConvolution extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralDeformableConvolutionProps) {
    const fields = captureNeuralConvolutionProps(props);
    const {
      groups = 1,
      offsetGroups = 1,
      offsets,
      modulation
    } = captureConstructionFields(props, ['groups', 'offsetGroups', 'offsets', 'modulation']);
    const id = fields.id ?? 'neural-deformable-convolution';
    const plan = planNeuralConvolution(id, fields.shape, groups, true);
    validateCapacity(id, 'offsetGroups', offsetGroups, 1, plan.inputChannels);
    validateRequirement(
      id,
      plan.inputChannels % offsetGroups === 0,
      'offsetGroups must divide shape.inputChannels'
    );
    super(
      id,
      fields.device,
      fields.output,
      plan.outputLength,
      getNeuralConvolutionShader(id, fields, plan, {offsetGroups, offsets, modulation})
    );
  }
}
