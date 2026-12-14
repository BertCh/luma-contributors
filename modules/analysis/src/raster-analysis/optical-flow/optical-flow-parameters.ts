// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

/** Three stride-two encoder stages reduce each input axis by this factor. */
export const RAFT_SMALL_DOWNSAMPLE = 8;
export const RAFT_SMALL_CORRELATION_LEVELS = 4;
export const RAFT_SMALL_CORRELATION_RADIUS = 3;
export const RAFT_SMALL_FEATURE_CHANNELS = 128;
export const RAFT_SMALL_HIDDEN_CHANNELS = 96;
export const RAFT_SMALL_CONTEXT_CHANNELS = 64;
export const RAFT_SMALL_CORRELATION_CHANNELS =
  RAFT_SMALL_CORRELATION_LEVELS * (2 * RAFT_SMALL_CORRELATION_RADIUS + 1) ** 2;
export const RAFT_SMALL_DEFAULT_ITERATIONS = 12;

/** Four levels need at least one cell on either axis of the coarsest level. */
export const MINIMUM_RASTER_OPTICAL_FLOW_AXIS = 64;
/** Bounds skinny rasters and the axis lengths of encoder and lookup dispatches. */
export const MAXIMUM_RASTER_OPTICAL_FLOW_AXIS = 512;
/** Bounds the level-zero correlation matrix to 1,024² float32 values (4 MiB). */
export const MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS = 65_536;
/** Bounds fixed recurrent work and the size of optional flow histories. */
export const MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS = 24;

export type RaftSmallWeightTensor = {
  /** Offset measured in float32 elements relative to the weights view. */
  offset: number;
  /** Convolution weights are OIHW; bias is a one-dimensional output-channel vector. */
  shape: readonly number[];
};

export type RaftSmallWeightLayout = {
  elementCount: number;
  tensors: Readonly<Record<string, RaftSmallWeightTensor>>;
};

export type GPURasterOpticalFlowWeights = {
  /** Packed GPU storage view supplied by the caller. */
  values: GraphDataView<'float32'>;
  layout: RaftSmallWeightLayout;
};

/** Declared calibrated sample domain. The first mode applies the torchvision transform. */
export type RasterOpticalFlowNormalization = 'zero-to-one' | 'minus-one-to-one';

export type RaftConvolution = {
  name: string;
  inputChannels: number;
  outputChannels: number;
  kernelSize: number;
  stride: number;
};

function convolution(
  name: string,
  inputChannels: number,
  outputChannels: number,
  kernelSize: number,
  stride = 1
): RaftConvolution {
  return {name, inputChannels, outputChannels, kernelSize, stride};
}

function encoder(name: string, outputChannels: number) {
  let inputChannels = 32;
  const stages = [32, 64, 96].flatMap((channels, stageIndex) =>
    [0, 1].map(blockIndex => {
      const prefix = `${name}.layer${stageIndex + 1}.${blockIndex}`;
      const stride = stageIndex > 0 && blockIndex === 0 ? 2 : 1;
      const bottleneckChannels = channels / 4;
      const block = {
        layers: [
          convolution(`${prefix}.convnormrelu1.0`, inputChannels, bottleneckChannels, 1),
          convolution(
            `${prefix}.convnormrelu2.0`,
            bottleneckChannels,
            bottleneckChannels,
            3,
            stride
          ),
          convolution(`${prefix}.convnormrelu3.0`, bottleneckChannels, channels, 1)
        ],
        projection:
          stride === 2
            ? convolution(`${prefix}.downsample.0`, inputChannels, channels, 1, stride)
            : undefined
      };
      inputChannels = channels;
      return block;
    })
  );
  return {
    stem: convolution(`${name}.convnormrelu.0`, 3, 32, 7, 2),
    stages,
    output: convolution(`${name}.conv`, inputChannels, outputChannels, 1)
  };
}

// Architecture of torchvision raft_small, based on Teed and Deng (ECCV 2020).
export const FEATURE_ENCODER = encoder('feature_encoder', RAFT_SMALL_FEATURE_CHANNELS);
export const CONTEXT_ENCODER = encoder(
  'context_encoder',
  RAFT_SMALL_HIDDEN_CHANNELS + RAFT_SMALL_CONTEXT_CHANNELS
);

const MOTION_PREFIX = 'update_block.motion_encoder';
const RECURRENT_PREFIX = 'update_block.recurrent_block.convgru1';
export const RECURRENT_INPUT_CHANNELS =
  RAFT_SMALL_HIDDEN_CHANNELS + RAFT_SMALL_CONTEXT_CHANNELS + 82;
export const MOTION_CORRELATION = convolution(
  `${MOTION_PREFIX}.convcorr1.0`,
  RAFT_SMALL_CORRELATION_CHANNELS,
  96,
  1
);
export const MOTION_FLOW_FIRST = convolution(`${MOTION_PREFIX}.convflow1.0`, 2, 64, 7);
export const MOTION_FLOW_SECOND = convolution(`${MOTION_PREFIX}.convflow2.0`, 64, 32, 3);
export const MOTION_OUTPUT = convolution(`${MOTION_PREFIX}.conv.0`, 128, 80, 3);
export const RECURRENT_UPDATE = convolution(
  `${RECURRENT_PREFIX}.convz`,
  RECURRENT_INPUT_CHANNELS,
  RAFT_SMALL_HIDDEN_CHANNELS,
  3
);
export const RECURRENT_RESET = convolution(
  `${RECURRENT_PREFIX}.convr`,
  RECURRENT_INPUT_CHANNELS,
  RAFT_SMALL_HIDDEN_CHANNELS,
  3
);
export const RECURRENT_CANDIDATE = convolution(
  `${RECURRENT_PREFIX}.convq`,
  RECURRENT_INPUT_CHANNELS,
  RAFT_SMALL_HIDDEN_CHANNELS,
  3
);
export const FLOW_HEAD_FIRST = convolution(
  'update_block.flow_head.conv1',
  RAFT_SMALL_HIDDEN_CHANNELS,
  128,
  3
);
export const FLOW_HEAD_SECOND = convolution('update_block.flow_head.conv2', 128, 2, 3);

export function getEncoderConvolutions(model: typeof FEATURE_ENCODER): RaftConvolution[] {
  return [
    model.stem,
    ...model.stages.flatMap(({layers, projection}) =>
      projection ? [...layers, projection] : layers
    ),
    model.output
  ];
}

const CONVOLUTIONS = [
  ...getEncoderConvolutions(FEATURE_ENCODER),
  ...getEncoderConvolutions(CONTEXT_ENCODER),
  MOTION_CORRELATION,
  MOTION_FLOW_FIRST,
  MOTION_FLOW_SECOND,
  MOTION_OUTPUT,
  RECURRENT_UPDATE,
  RECURRENT_RESET,
  RECURRENT_CANDIDATE,
  FLOW_HEAD_FIRST,
  FLOW_HEAD_SECOND
];

/** Canonical contiguous torchvision RAFT Small state layout. Weights are supplied separately. */
export function getRaftSmallWeightLayout(): RaftSmallWeightLayout {
  let elementCount = 0;
  const tensors: Record<string, RaftSmallWeightTensor> = {};
  for (const {name, inputChannels, outputChannels, kernelSize} of CONVOLUTIONS) {
    tensors[`${name}.weight`] = {
      offset: elementCount,
      shape: [outputChannels, inputChannels, kernelSize, kernelSize]
    };
    elementCount += outputChannels * inputChannels * kernelSize ** 2;
    tensors[`${name}.bias`] = {offset: elementCount, shape: [outputChannels]};
    elementCount += outputChannels;
  }
  return {elementCount, tensors};
}
