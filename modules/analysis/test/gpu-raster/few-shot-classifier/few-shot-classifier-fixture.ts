// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUEmbeddingFewShotClassifierStateWordCount,
  GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH,
  type GPUEmbeddingFewShotClassifierProps
} from '../../../src/raster-analysis/few-shot-classifier/index';

export const MISSING_CLASS = 0xffffffff;
export const FEW_SHOT_GRID: GPURasterMetadata = {
  width: 4,
  height: 3,
  affine: [0, 2, 10, -3, 1, 20],
  pixelInterpretation: 'area'
};

export const FEW_SHOT_VECTORS = [
  1,
  0,
  0,
  1,
  1,
  1,
  2,
  2,
  0,
  -1,
  NaN,
  0,
  0,
  0,
  -1,
  0,
  1,
  0,
  0,
  2,
  3,
  0,
  -1,
  -1
];
export const FEW_SHOT_MASK = [7, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1];

export type FewShotEdit = {
  slot: number;
  classIndex: number;
  position: readonly [number, number];
};

export const FIRST_EDITS: readonly FewShotEdit[] = [
  {slot: 0, classIndex: 0, position: [11, 19]}, // cell (0, 0)
  {slot: 1, classIndex: 1, position: [11, 16]} // cell (1, 0)
];
export const CORRECTIONS: readonly FewShotEdit[] = [
  {slot: 0, classIndex: 1, position: [13, 20]}, // move and relabel to cell (0, 1)
  {slot: 1, classIndex: 2, position: [11, 16]}, // relabel in place
  {slot: 2, classIndex: 0, position: [15, 15]}, // cell (2, 2)
  {slot: 3, classIndex: 0, position: [15, 15]} // a second label on the same pixel
];
export const MIXED_EDITS: readonly FewShotEdit[] = [
  {slot: 2, classIndex: MISSING_CLASS, position: [NaN, NaN]},
  {slot: 4, classIndex: 0, position: [11, 19]}, // out-of-range slot
  {slot: 0, classIndex: 3, position: [11, 19]}, // out-of-range class
  {slot: 1, classIndex: 0, position: [100, 100]}, // outside the grid
  {slot: 0, classIndex: 0, position: [15, 21]}, // masked cell (0, 2)
  {slot: 1, classIndex: 0, position: [13, 17]} // nonfinite embedding at cell (1, 1)
];
export const REPEATED_SLOT_EDITS: readonly FewShotEdit[] = [
  {slot: 3, classIndex: MISSING_CLASS, position: [NaN, NaN]},
  {slot: 0, classIndex: MISSING_CLASS, position: [NaN, NaN]},
  {slot: 0, classIndex: 1, position: [15, 18]},
  {slot: 0, classIndex: 1, position: [13, 20]}
];

export type FewShotViewFactory = <Format extends 'float32' | 'uint32'>(
  format: Format,
  length: number,
  name: string
) => GraphDataView<Format>;

export function createFewShotFixtureProps(
  view: FewShotViewFactory,
  method: 'prototype' | 'knn' = 'prototype',
  grid: GPURasterMetadata = FEW_SHOT_GRID
): GPUEmbeddingFewShotClassifierProps {
  const dimensions = 2;
  const classCount = 3;
  const labelCapacity = 4;
  const editCapacity = 6;
  const pixelCount = grid.width * grid.height;
  return {
    grid,
    dimensions,
    classCount,
    labelCapacity,
    editCapacity,
    method,
    ...(method === 'knn' ? {neighborCount: 2} : {}),
    vectors: view('float32', pixelCount * dimensions, 'vectors'),
    mask: view('uint32', pixelCount, 'mask'),
    positions: view('float32', editCapacity * 2, 'positions'),
    edits: view('uint32', editCapacity * 2, 'edits'),
    parameters: view('uint32', GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH, 'parameters'),
    state: {
      words: view(
        'uint32',
        getGPUEmbeddingFewShotClassifierStateWordCount(
          pixelCount,
          dimensions,
          classCount,
          labelCapacity
        ),
        'state-words'
      ),
      memoryVectors: view('float32', labelCapacity * dimensions, 'state-vectors'),
      memoryClasses: view('uint32', labelCapacity, 'state-classes')
    },
    output: {
      labels: view('uint32', pixelCount, 'labels'),
      probabilities: view('float32', pixelCount * classCount, 'probabilities'),
      margin: view('float32', pixelCount, 'margin'),
      validity: view('uint32', pixelCount, 'validity'),
      prototypes: view('float32', classCount * dimensions, 'prototypes'),
      classCounts: view('uint32', classCount, 'class-counts'),
      suggestions: {
        ids: view('uint32', 2, 'suggestions'),
        status: {
          count: view('uint32', 1, 'suggestion-count'),
          requiredCount: view('uint32', 1, 'required-count'),
          overflow: view('uint32', 1, 'overflow')
        }
      },
      status: {
        invalidCount: view('uint32', 1, 'invalid-count'),
        candidateOverflow: view('uint32', 1, 'candidate-overflow'),
        complete: view('uint32', 1, 'complete')
      }
    }
  };
}
