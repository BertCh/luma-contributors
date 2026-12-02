// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';

/** XFeat aligns the four backbone resolutions by resizing input to multiples of 32. */
export const XFEAT_IMAGE_ALIGNMENT = 32;
/** Limits the largest full-resolution activations and the sort of per-pixel scores. */
export const MAXIMUM_XFEAT_IMAGE_AXIS = 512;
/** Bounds the exact mutual search to at most this many candidates per direction. */
export const MAXIMUM_XFEAT_KEYPOINT_COUNT = 4096;
/** Bounds the parallel hypothesis-by-match scoring grid. */
export const MAXIMUM_XFEAT_AFFINE_HYPOTHESES = 256;
export const XFEAT_DESCRIPTOR_DIMENSIONS = 64;
export const XFEAT_PARAMETER_COUNT = 5;
/** Six affine coefficients followed by one hypothesis validity word. @internal */
export const XFEAT_AFFINE_MODEL_WORD_COUNT = 7;

/** Custom backbone widths for small models. The descriptor and logit output widths stay fixed. */
export type XFeatChannels = {
  stem: number;
  downsample: number;
  residual: number;
  pyramid: number;
  deep: number;
  keypoint: number;
};

export const XFEAT_CHECKPOINT_CHANNELS: Readonly<XFeatChannels> = Object.freeze({
  stem: 4,
  downsample: 8,
  residual: 24,
  pyramid: 64,
  deep: 128,
  keypoint: 64
});

export type GPUImageFeatureMatchParameters = {
  /** Minimum softmax probability before 5 × 5 NMS. Default 0.05. */
  detectionThreshold?: number;
  /** Inclusive mutual-neighbour cosine threshold. Default 0.82. */
  cosineThreshold?: number;
  /** Inclusive affine inlier radius in second-image pixels. Default 2. */
  inlierRadius?: number;
  /** Unsigned 32-bit affine hypothesis seed. Default 0. */
  seed?: number;
};

/** Pack a per-frame record for a caller-owned float32 GPUParameterBuffer. */
export function getGPUImageFeatureMatchParameterValues(
  options: GPUImageFeatureMatchParameters = {},
  id = 'image-feature-match'
): Float32Array {
  const {detectionThreshold = 0.05, cosineThreshold = 0.82, inlierRadius = 2, seed = 0} = options;
  validateFiniteNumber(id, 'detectionThreshold', detectionThreshold, 0, 1);
  validateFiniteNumber(id, 'cosineThreshold', cosineThreshold, -1, 1);
  validateFiniteNumber(id, 'inlierRadius', inlierRadius, 0, MAXIMUM_XFEAT_IMAGE_AXIS);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  return new Float32Array([
    detectionThreshold,
    cosineThreshold,
    inlierRadius,
    seed & 0xffff,
    seed >>> 16
  ]);
}

type Activation = 'relu' | 'linear' | 'sigmoid';
export type XFeatConvolution = {
  name: string;
  inputChannels: number;
  outputChannels: number;
  kernel: number;
  stride: number;
  activation: Activation;
};

/** Sparse XFeat inference layers in dependency order and in checkpoint naming order per block. */
export function getXFeatArchitecture(channels: XFeatChannels = XFEAT_CHECKPOINT_CHANNELS) {
  const {stem, downsample, residual, pyramid, deep, keypoint} = channels;
  function block(
    prefix: string,
    widths: number[],
    strides: number[],
    kernels: number[],
    lastActivation: Activation = 'relu'
  ): XFeatConvolution[] {
    return widths.slice(1).map((outputChannels, index) => ({
      name: `${prefix}.${index}`,
      inputChannels: widths[index],
      outputChannels,
      kernel: kernels[index],
      stride: strides[index],
      activation: index === widths.length - 2 ? lastActivation : 'relu'
    }));
  }
  const skip: XFeatConvolution = {
    name: 'skip1.1',
    inputChannels: 1,
    outputChannels: residual,
    kernel: 1,
    stride: 1,
    activation: 'linear'
  };
  return {
    skip,
    block1: block(
      'block1',
      [1, stem, downsample, downsample, residual],
      [1, 2, 1, 2],
      [3, 3, 3, 3]
    ),
    block2: block('block2', [residual, residual, residual], [1, 1], [3, 3]),
    block3: block(
      'block3',
      [residual, pyramid, pyramid, XFEAT_DESCRIPTOR_DIMENSIONS],
      [2, 1, 1],
      [3, 3, 1]
    ),
    block4: block(
      'block4',
      [XFEAT_DESCRIPTOR_DIMENSIONS, pyramid, pyramid, XFEAT_DESCRIPTOR_DIMENSIONS],
      [2, 1, 1],
      [3, 3, 3]
    ),
    block5: block(
      'block5',
      [XFEAT_DESCRIPTOR_DIMENSIONS, deep, deep, deep, XFEAT_DESCRIPTOR_DIMENSIONS],
      [2, 1, 1, 1],
      [3, 3, 3, 1]
    ),
    fusion: block(
      'block_fusion',
      [XFEAT_DESCRIPTOR_DIMENSIONS, pyramid, pyramid, XFEAT_DESCRIPTOR_DIMENSIONS],
      [1, 1, 1],
      [3, 3, 1],
      'linear'
    ),
    reliability: block(
      'heatmap_head',
      [XFEAT_DESCRIPTOR_DIMENSIONS, pyramid, pyramid, 1],
      [1, 1, 1],
      [1, 1, 1],
      'sigmoid'
    ),
    keypoints: block(
      'keypoint_head',
      [64, keypoint, keypoint, keypoint, 65],
      [1, 1, 1, 1],
      [1, 1, 1, 1],
      'linear'
    )
  };
}

export type XFeatWeightLayer = Readonly<{
  shard: number;
  offset: number;
  shape: readonly [number, number, number, number];
}>;

/** Each layer packs OIHW kernel coefficients followed immediately by one bias per output channel. */
export type XFeatWeightLayout = Readonly<{
  shardLengths: readonly number[];
  layers: Readonly<Record<string, XFeatWeightLayer>>;
}>;

export function getXFeatConvolutionShape(layer: XFeatConvolution): XFeatWeightLayer['shape'] {
  return [layer.outputChannels, layer.inputChannels, layer.kernel, layer.kernel];
}

export function getXFeatConvolutionWeightCount(layer: XFeatConvolution): number {
  return layer.outputChannels * (layer.inputChannels * layer.kernel ** 2 + 1);
}

/** Default weight packing, with one independently bindable shard for each block or head. */
export function getXFeatWeightLayout(
  channels: XFeatChannels = XFEAT_CHECKPOINT_CHANNELS
): XFeatWeightLayout {
  const layers: Record<string, XFeatWeightLayer> = {};
  const shardLengths = Object.values(getXFeatArchitecture(channels)).map((stage, shard) => {
    let offset = 0;
    for (const layer of Array.isArray(stage) ? stage : [stage]) {
      layers[layer.name] = {shard, offset, shape: getXFeatConvolutionShape(layer)};
      offset += getXFeatConvolutionWeightCount(layer);
    }
    return offset;
  });
  return {shardLengths, layers};
}
