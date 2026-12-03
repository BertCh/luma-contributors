// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUModelCapability,
  GPUModelInputSchema
} from '../../../src/raster-analysis/model-tensor/model-capability';

export const ROTATED_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [2, 3, 400000000, 4, -1, -100000000],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'local'},
  level: 0,
  levelZeroOrigin: [11, 13]
};

export function makeModel(
  options: {
    input?: Partial<GPUModelInputSchema>;
    output?: GPUModelCapability['output'];
    weights?: GPUModelCapability['weights'];
    estimateMemory?: GPUModelCapability['estimateMemory'];
  } = {}
): GPUModelCapability {
  return {
    id: 'example-vision-model',
    task: 'dense regression',
    input: {
      bands: [{name: 'red', normalization: {kind: 'mean-std', mean: 0, standardDeviation: 1}}],
      layout: 'NCHW',
      dtype: 'float32',
      tileSize: [32, 32],
      paddingMultiple: 4,
      padding: 'reflect',
      receptiveField: [9, 9],
      recommendedHalo: [4, 4],
      ...options.input
    },
    output: options.output ?? {
      kind: 'regression',
      dtype: 'float32',
      layout: 'NCHW',
      outputStride: 1,
      bandNames: ['value']
    },
    weights: options.weights ?? {format: 'safetensors'},
    license: 'MIT',
    estimateMemory:
      options.estimateMemory ??
      (([width, height]) => ({weightsBytes: 128, peakActivationBytes: width * height * 16}))
  };
}

export function makeCenteredConvolutionModel(): GPUModelCapability {
  return makeModel({
    input: {paddingMultiple: 1},
    output: {
      kind: 'regression',
      dtype: 'float32',
      layout: 'NCHW',
      outputStride: 2,
      bandNames: ['center'],
      predictionGrid: {
        kind: 'explicit',
        origin: [0, 0],
        extent: ([width, height]) => [Math.ceil(width / 2), Math.ceil(height / 2)]
      }
    }
  });
}
