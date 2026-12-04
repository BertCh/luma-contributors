// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeModel, ROTATED_GRID} from '../model-tensor/model-tensor-fixtures';
import {restoreModelTileOnCPU} from '../model-tensor/model-tensor-oracle';

export const UNKNOWN = 0xffffffff;

/** The sort and double-precision normalization are independent of the shader's insertion scan. */
export function decodeMaskOnCPU(
  options: Parameters<typeof restoreModelTileOnCPU>[0] & {
    topK: number;
    confidenceThreshold?: number;
  }
) {
  const {values, validity: mappedValidity} = restoreModelTileOnCPU({...options, softmax: false});
  const cellCount = mappedValidity.length;
  const classCount = values.length / cellCount;
  const {topK, confidenceThreshold = 0, predictionComplete = 1} = options;
  const threshold = Math.fround(confidenceThreshold);
  const validThreshold = Number.isFinite(threshold) && threshold >= 0 && threshold <= 1;
  const complete = Number(validThreshold && predictionComplete === 1);
  const classIds = new Uint32Array(cellCount).fill(UNKNOWN);
  const validity = new Uint32Array(cellCount);
  const topClassIds = new Uint32Array(topK * cellCount).fill(UNKNOWN);
  const topProbabilities = new Float32Array(topK * cellCount).fill(NaN);
  for (let cell = 0; cell < cellCount; cell++) {
    if (!validThreshold || mappedValidity[cell] === 0) continue;
    const scores = Array.from({length: classCount}, (_, index) => ({
      classIndex: index,
      // Mapping is independent in float64. Ranking and softmax consume the stored float32 logits.
      score: Math.fround(values[index * cellCount + cell])
    }));
    if (scores.some(({score}) => !Number.isFinite(score))) continue;
    scores.sort(
      (first, second) => second.score - first.score || first.classIndex - second.classIndex
    );
    const weights = scores.map(({score}) => Math.exp(score - scores[0].score));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    for (let rank = 0; rank < topK; rank++) {
      topClassIds[rank * cellCount + cell] = scores[rank].classIndex;
      topProbabilities[rank * cellCount + cell] = weights[rank] / total;
    }
    if (topProbabilities[cell] >= threshold) {
      classIds[cell] = topClassIds[cell];
      validity[cell] = 1;
    }
  }
  return {classIds, validity, topClassIds, topProbabilities, complete};
}

export function makeLogitModel(
  layout: 'NCHW' | 'NHWC' = 'NCHW',
  dtype: 'float32' | 'float16' = 'float32',
  classNames: readonly string[] = ['water', 'land', 'ice']
) {
  return makeModel({
    input: {paddingMultiple: 1},
    output: {kind: 'logit', dtype, layout, outputStride: 1, classNames}
  });
}

export function makeMidpointTieScene() {
  const sourceGrid = {...ROTATED_GRID, width: 3, height: 1};
  return {
    sourceGrid,
    sourceSize: [3, 1] as const,
    modelSize: [2, 1] as const,
    model: makeLogitModel('NCHW', 'float32', ['first', 'second']),
    predictions: new Float32Array([1, 1, 1, 1 + 2 ** -23]),
    inputValidity: new Uint32Array([1, 1]),
    topK: 2
  };
}

export function makeTranslatedMaskScene() {
  const sourceGrid = {...ROTATED_GRID, width: 7};
  const sourceSize = [7, 2] as const;
  const model = makeModel({
    input: {paddingMultiple: 4},
    output: {
      kind: 'logit',
      dtype: 'float32',
      layout: 'NCHW',
      outputStride: 2,
      classNames: ['water', 'land', 'ice'],
      predictionGrid: {kind: 'explicit', origin: [-2, 0.5], extent: [5, 1]}
    }
  });
  // Centers -2, 0, 2, 4, 6. Crop the first; retain the last but mark one of its classes NaN.
  // Columns 1 and 3 interpolate equal winners from different pairs of centers.
  const predictions = new Float32Array([
    NaN,
    1000,
    1004,
    1000,
    1000,
    1000,
    1004,
    1000,
    1000,
    NaN,
    1000,
    1000,
    1000,
    1004,
    1004
  ]);
  const inputValidity = new Uint32Array(8 * 4);
  inputValidity.set([1, 5, 1, 1, 1, 1, 1]);
  inputValidity.set([0, 1, 1, 1, 1, 1, 1], 8);
  const sourceValidity = new Uint32Array(14).fill(1);
  sourceValidity[9] = 0;
  const predictionValidity = new Uint32Array([1, 1, 3, 1, 1]);
  return {
    model,
    sourceGrid,
    sourceSize,
    modelSize: sourceSize,
    predictions,
    inputValidity,
    sourceValidity,
    predictionValidity,
    topK: 2
  };
}
