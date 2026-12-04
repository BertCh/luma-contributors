// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeModel, ROTATED_GRID} from '../model-tensor/model-tensor-fixtures';
import {decodeMaskOnCPU, makeLogitModel, UNKNOWN} from './mask-decode-oracle';

type MaskMeanInputs = Omit<Parameters<typeof decodeMaskOnCPU>[0], 'predictions' | 'softmax'> & {
  dimensions: number;
  embeddings: Float32Array;
  classMeans: Float32Array;
  classMeanValidity?: Uint32Array;
};

/** Independent binary64 distances in a compact schema containing only the available means. */
export function getMaskMeanLogitsOnCPU({
  model,
  dimensions,
  embeddings,
  classMeans,
  classMeanValidity
}: MaskMeanInputs) {
  if (model.output.kind !== 'logit') throw new Error('The fixture must have a logit schema');
  const rows = model.output.classNames.map((_, index) =>
    Array.from(classMeans.subarray(index * dimensions, (index + 1) * dimensions))
  );
  const classIndices = rows.flatMap((row, index) =>
    row.every(Number.isFinite) && classMeanValidity?.[index] !== 0 ? [index] : []
  );
  const cellCount = embeddings.length / dimensions;
  const predictions = new Float64Array(cellCount * classIndices.length).fill(NaN);
  const componentLimit = Math.fround(2 ** 62 * Math.sqrt(3 / dimensions));
  const withinRange = (row: number[]) =>
    row.every(component => Math.abs(component) <= componentLimit);
  if (classIndices.some(classIndex => !withinRange(rows[classIndex]))) {
    return {predictions, classIndices};
  }
  for (let cell = 0; cell < cellCount; cell++) {
    const embedding = Array.from(embeddings.subarray(cell * dimensions, (cell + 1) * dimensions));
    if (!withinRange(embedding)) continue;
    // Apply the admission ceiling to float32 accumulation under round-to-nearest. Keep
    // binary64 distances as the independent reference for the resulting logits.
    const exceedsDistanceLimit = classIndices.some(classIndex => {
      const squaredDistance = embedding.reduce((distance, component, dimension) => {
        const difference = Math.fround(component - rows[classIndex][dimension]);
        return Math.fround(distance + Math.fround(difference ** 2));
      }, 0);
      return squaredDistance > 2 ** 125;
    });
    if (exceedsDistanceLimit) continue;
    const squaredDistances = classIndices.map(classIndex =>
      embedding.reduce(
        (distance, component, dimension) =>
          distance + (component - rows[classIndex][dimension]) ** 2,
        0
      )
    );
    squaredDistances.forEach((distance, classIndex) => {
      const index =
        model.output.layout === 'NCHW'
          ? classIndex * cellCount + cell
          : cell * classIndices.length + classIndex;
      predictions[index] = -distance;
    });
  }
  return {predictions, classIndices};
}

export function makeMaskMeanThresholdScene() {
  const size = [1, 1] as const;
  return {
    sourceGrid: {...ROTATED_GRID, width: 1, height: 1},
    sourceSize: size,
    modelSize: size,
    model: makeLogitModel('NHWC', 'float32', ['winner', 'runner-up']),
    dimensions: 2,
    embeddings: new Float32Array([0, 0]),
    classMeans: new Float32Array([0, 0, 4, 0.5]),
    inputValidity: new Uint32Array([1]),
    confidenceThreshold: 1 - 2 ** -24,
    topK: 1
  };
}

export function makeMaskMeanBoundaryScene() {
  const size = [3, 1] as const;
  return {
    sourceGrid: {...ROTATED_GRID, width: 3, height: 1},
    sourceSize: size,
    modelSize: size,
    model: makeLogitModel('NHWC', 'float32', ['origin']),
    dimensions: 3,
    embeddings: new Float32Array([
      2 ** 62,
      2 ** 62,
      0,
      2 ** 62,
      2 ** 62,
      2 ** 50,
      2 ** 62,
      2 ** 62,
      2 ** 60
    ]),
    classMeans: new Float32Array([0, 0, 0]),
    inputValidity: new Uint32Array([1, 1, 1]),
    topK: 1
  };
}

export function decodeMaskMeansOnCPU(options: MaskMeanInputs) {
  const {predictions, classIndices} = getMaskMeanLogitsOnCPU(options);
  const {sourceSize, model, topK, predictionComplete = 1, confidenceThreshold = 0} = options;
  const cellCount = sourceSize[0] * sourceSize[1];
  const classIds = new Uint32Array(cellCount).fill(UNKNOWN);
  const topClassIds = new Uint32Array(cellCount * topK).fill(UNKNOWN);
  const topProbabilities = new Float32Array(cellCount * topK).fill(NaN);
  if (model.output.kind !== 'logit') throw new Error('The fixture must have a logit schema');
  if (classIndices.length === 0) {
    const threshold = Math.fround(confidenceThreshold);
    const complete = Number(predictionComplete === 1 && threshold >= 0 && threshold <= 1);
    return {
      classIds,
      validity: new Uint32Array(cellCount),
      topClassIds,
      topProbabilities,
      complete
    };
  }
  const classNames = model.output.classNames;
  const result = decodeMaskOnCPU({
    ...options,
    model: {
      ...model,
      output: {...model.output, classNames: classIndices.map(index => classNames[index])}
    },
    predictions,
    topK: Math.min(topK, classIndices.length)
  });
  result.classIds.forEach((index, cell) => {
    classIds[cell] = classIndices[index] ?? UNKNOWN;
  });
  result.topClassIds.forEach((index, slot) => {
    topClassIds[slot] = classIndices[index] ?? UNKNOWN;
    topProbabilities[slot] = result.topProbabilities[slot];
  });
  return {
    classIds,
    validity: result.validity,
    topClassIds,
    topProbabilities,
    complete: result.complete
  };
}

export function makeMaskMeanScene(layout: 'NCHW' | 'NHWC' = 'NCHW') {
  const sourceGrid = {...ROTATED_GRID, width: 7};
  const sourceSize = [7, 2] as const;
  return {
    sourceGrid,
    sourceSize,
    modelSize: sourceSize,
    model: makeModel({
      input: {paddingMultiple: 1},
      output: {
        kind: 'logit',
        dtype: 'float32',
        layout,
        outputStride: 2,
        classNames: ['left', 'absent', 'right', 'other'],
        predictionGrid: {kind: 'explicit', origin: [-2, 0.5], extent: [5, 1]}
      }
    }),
    dimensions: 2,
    // The translated first sample is cropped. Prediction centers 0 and 2 tie classes 0 and 2
    // when their scores are interpolated at source column 1.
    embeddings: new Float32Array([NaN, 0, 0, 0, 2, 1, 0, 2, NaN, 2]),
    classMeans: new Float32Array([0, 0, 1, 0, 2, 0, 0, 2]),
    classMeanValidity: new Uint32Array([1, 0, 2, 1]),
    inputValidity: new Uint32Array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]),
    predictionValidity: new Uint32Array([1, 1, 7, 1, 1]),
    sourceValidity: new Uint32Array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1]),
    confidenceThreshold: 0.6,
    topK: 4
  };
}
