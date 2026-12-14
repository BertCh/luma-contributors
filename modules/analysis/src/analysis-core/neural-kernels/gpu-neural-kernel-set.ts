// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {GPUNeuralActivation, type GPUNeuralActivationProps} from './gpu-neural-activation';
import {GPUNeuralConvolution, type GPUNeuralConvolutionProps} from './gpu-neural-convolution';
import {
  GPUNeuralDeformableConvolution,
  type GPUNeuralDeformableConvolutionProps
} from './gpu-neural-deformable-convolution';
import {
  GPUNeuralDepthwiseConvolution,
  type GPUNeuralDepthwiseConvolutionProps
} from './gpu-neural-depthwise-convolution';
import {
  GPUNeuralFlashAttention,
  type GPUNeuralFlashAttentionProps
} from './gpu-neural-flash-attention';
import {GPUNeuralMatMul, type GPUNeuralMatMulProps} from './gpu-neural-mat-mul';
import {
  GPUNeuralResidualLayerNorm,
  type GPUNeuralResidualLayerNormProps
} from './gpu-neural-residual-layer-norm';
import {
  GPUNeuralRotaryEmbedding,
  type GPUNeuralRotaryEmbeddingProps
} from './gpu-neural-rotary-embedding';

export type GPUNeuralKernelSetProps =
  | {kind: 'mat-mul'; props: GPUNeuralMatMulProps}
  | {kind: 'convolution'; props: GPUNeuralConvolutionProps}
  | {kind: 'depthwise-convolution'; props: GPUNeuralDepthwiseConvolutionProps}
  | {kind: 'deformable-convolution'; props: GPUNeuralDeformableConvolutionProps}
  | {kind: 'flash-attention'; props: GPUNeuralFlashAttentionProps}
  | {kind: 'rotary-embedding'; props: GPUNeuralRotaryEmbeddingProps}
  | {kind: 'residual-layer-norm'; props: GPUNeuralResidualLayerNormProps}
  | {kind: 'activation'; props: GPUNeuralActivationProps};

function createContributor(config: GPUNeuralKernelSetProps) {
  validateRequirement(
    'neural-kernel-set',
    Boolean(config),
    'props must supply the selected kernel configuration'
  );
  const {kind, props} = config;
  validateRequirement(
    'neural-kernel-set',
    Boolean(props),
    'props must supply the selected kernel configuration'
  );
  switch (kind) {
    case 'mat-mul':
      return new GPUNeuralMatMul(props);
    case 'convolution':
      return new GPUNeuralConvolution(props);
    case 'depthwise-convolution':
      return new GPUNeuralDepthwiseConvolution(props);
    case 'deformable-convolution':
      return new GPUNeuralDeformableConvolution(props);
    case 'flash-attention':
      return new GPUNeuralFlashAttention(props);
    case 'rotary-embedding':
      return new GPUNeuralRotaryEmbedding(props);
    case 'residual-layer-norm':
      return new GPUNeuralResidualLayerNorm(props);
    case 'activation':
      return new GPUNeuralActivation(props);
    default:
      validateRequirement(
        'neural-kernel-set',
        false,
        'kind must be mat-mul, convolution, depthwise-convolution, deformable-convolution, flash-attention, rotary-embedding, residual-layer-norm or activation'
      );
  }
}

/** Selects one neural contributor whose exact-shape buffers are supplied by the caller. */
export class GPUNeuralKernelSet implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly contributor: ReturnType<typeof createContributor>;

  constructor(config: GPUNeuralKernelSetProps) {
    const contributor = createContributor(config);
    this.contributor = contributor;
    this.id = contributor.id;
    this.estimatedCommandNodeCount = contributor.estimatedCommandNodeCount;
  }

  getCommandNodes<GraphParameters>(
    graph: GPUCommandGraph<GraphParameters>
  ): readonly GPUCommandNode<GraphParameters>[] {
    return this.contributor.getCommandNodes(graph);
  }
}
