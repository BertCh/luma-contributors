// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  neuralElementCount,
  NEURAL_MAXIMUM_WORD_COUNT,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';
import type {GPUNeuralActivationKind} from './neural-activation-wgsl';
import type {GPUNeuralWeights} from './neural-quantized-weights';

/** Convolution dimensions. Padding is symmetric on each axis. */
export type NeuralConvolutionShape = {
  batchSize: number;
  inputChannels: number;
  outputChannels: number;
  inputHeight: number;
  inputWidth: number;
  kernelHeight: number;
  kernelWidth: number;
  strideY?: number;
  strideX?: number;
  paddingY?: number;
  paddingX?: number;
  dilationY?: number;
  dilationX?: number;
};

export type GPUNeuralConvolutionBaseProps = GPUNeuralKernelProps & {
  shape: NeuralConvolutionShape;
  /** Packed [batchSize, inputChannels, inputHeight, inputWidth]. */
  input: NeuralFloatView;
  /** Packed [outputChannels, inputChannels / groups, kernelHeight, kernelWidth]. */
  weights: GPUNeuralWeights;
  /** [outputChannels], added before the activation. */
  bias?: NeuralFloatView;
  activation?: GPUNeuralActivationKind;
  /** Same NCHW layout as output.values, added after the activation. */
  residual?: NeuralFloatView;
};

const CONVOLUTION_FIELDS = [
  'id',
  'device',
  'output',
  'shape',
  'input',
  'weights',
  'bias',
  'activation',
  'residual'
] as const;

/** Snapshot the common view identities and configuration before deriving the convolution plan. */
export function captureNeuralConvolutionProps<Props extends GPUNeuralConvolutionBaseProps>(
  props: Props
) {
  return captureConstructionFields(props, CONVOLUTION_FIELDS);
}

/** Signed integer coordinate range in the zero-padding sampler. */
const NEURAL_MAXIMUM_CONVOLUTION_AXIS = 0x7fffffff;
/** Deformable sampling uses f32 for integer pixel centers plus fractional offsets. */
const NEURAL_MAXIMUM_DEFORMABLE_AXIS = 2 ** 23;

export const DEPTHWISE_GROUPS = Symbol('depthwise-groups');

function planConvolutionAxis(
  id: string,
  axis: 'Y' | 'X',
  input: number,
  kernel: number,
  stride: number,
  padding: number,
  dilation: number,
  limit: number
): number {
  const dimension = axis === 'Y' ? 'Height' : 'Width';
  validateCapacity(id, `shape.input${dimension}`, input, 1, limit);
  validateCapacity(id, `shape.kernel${dimension}`, kernel, 1, limit);
  validateCapacity(id, `shape.stride${axis}`, stride, 1, limit);
  validateCapacity(id, `shape.padding${axis}`, padding, 0, limit);
  validateCapacity(id, `shape.dilation${axis}`, dilation, 1, limit);
  const padded = input + 2 * padding;
  validateCapacity(id, `shape.input${dimension} with padding`, padded, 1, limit);
  const effectiveKernel = (kernel - 1) * dilation + 1;
  validateCapacity(id, `shape.kernel${dimension} with dilation`, effectiveKernel, 1, padded);
  return 1 + Math.floor((padded - effectiveKernel) / stride);
}

function planConvolutionSpatialShape(id: string, shape: NeuralConvolutionShape, limit: number) {
  validateRequirement(id, Boolean(shape), 'shape must supply spatial dimensions');
  const {
    inputHeight,
    inputWidth,
    kernelHeight,
    kernelWidth,
    strideY = 1,
    strideX = 1,
    paddingY = 0,
    paddingX = 0,
    dilationY = 1,
    dilationX = 1
  } = captureConstructionFields(shape, [
    'inputHeight',
    'inputWidth',
    'kernelHeight',
    'kernelWidth',
    'strideY',
    'strideX',
    'paddingY',
    'paddingX',
    'dilationY',
    'dilationX'
  ]);
  const outputHeight = planConvolutionAxis(
    id,
    'Y',
    inputHeight,
    kernelHeight,
    strideY,
    paddingY,
    dilationY,
    limit
  );
  const outputWidth = planConvolutionAxis(
    id,
    'X',
    inputWidth,
    kernelWidth,
    strideX,
    paddingX,
    dilationX,
    limit
  );
  return {
    inputHeight,
    inputWidth,
    kernelHeight,
    kernelWidth,
    strideY,
    strideX,
    paddingY,
    paddingX,
    dilationY,
    dilationX,
    outputHeight,
    outputWidth
  };
}

/** Returns the NCHW spatial output size independently of the number of channel groups. */
export function getNeuralConvolutionOutputShape(shape: NeuralConvolutionShape) {
  const {outputHeight, outputWidth} = planConvolutionSpatialShape(
    'neural-convolution',
    shape,
    NEURAL_MAXIMUM_CONVOLUTION_AXIS
  );
  return {outputHeight, outputWidth};
}

export function planNeuralConvolution(
  id: string,
  inputShape: NeuralConvolutionShape,
  groups: number | typeof DEPTHWISE_GROUPS,
  deformable = false
) {
  validateRequirement(
    id,
    Boolean(inputShape),
    'shape must supply batch, channel and spatial dimensions'
  );
  const {batchSize, inputChannels, outputChannels} = captureConstructionFields(inputShape, [
    'batchSize',
    'inputChannels',
    'outputChannels'
  ]);
  const groupCount = groups === DEPTHWISE_GROUPS ? inputChannels : groups;
  validateCapacity(id, 'shape.batchSize', batchSize, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateCapacity(id, 'shape.inputChannels', inputChannels, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateCapacity(id, 'shape.outputChannels', outputChannels, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateCapacity(id, 'groups', groupCount, 1, inputChannels);
  validateRequirement(
    id,
    inputChannels % groupCount === 0 && outputChannels % groupCount === 0,
    'groups must divide shape.inputChannels and shape.outputChannels'
  );
  const limit = deformable ? NEURAL_MAXIMUM_DEFORMABLE_AXIS : NEURAL_MAXIMUM_CONVOLUTION_AXIS;
  const spatial = planConvolutionSpatialShape(id, inputShape, limit);
  const {inputHeight, inputWidth, kernelHeight, kernelWidth, outputHeight, outputWidth} = spatial;
  const inputChannelsPerGroup = inputChannels / groupCount;
  const outputChannelsPerGroup = outputChannels / groupCount;
  const kernelArea = neuralElementCount(id, 'kernel area', kernelHeight, kernelWidth);
  const outputArea = neuralElementCount(id, 'output spatial area', outputHeight, outputWidth);
  const outputLength = neuralElementCount(
    id,
    'output.values element count',
    batchSize,
    outputChannels,
    outputArea
  );
  const inputLength = neuralElementCount(
    id,
    'input element count',
    batchSize,
    inputChannels,
    inputHeight,
    inputWidth
  );
  const inner = neuralElementCount(id, 'weights row width', inputChannelsPerGroup, kernelArea);
  neuralElementCount(id, 'weights element count', outputChannels, inner);
  return {
    batchSize,
    inputChannels,
    outputChannels,
    ...spatial,
    groupCount,
    kernelArea,
    outputArea,
    inputChannelsPerGroup,
    outputChannelsPerGroup,
    inputLength,
    outputLength,
    inner
  };
}

export type NeuralConvolutionPlan = ReturnType<typeof planNeuralConvolution>;
