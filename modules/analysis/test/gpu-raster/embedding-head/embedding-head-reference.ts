// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterEmbeddingHeadModel} from '../../../src/raster-analysis/embedding-head/index';

export const GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [2, 0.5, 100, -0.25, -3, 200],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'EPSG:32610'},
  level: 2,
  levelZeroOrigin: [4, 8]
};
export const VECTORS = Float32Array.of(2, 1, 0, 2, 99, 99, NaN, 1, 100, 0, -2, 0);
export const VALIDITY = Uint32Array.of(1, 1, 0, 1, 2, 1);
export const LINEAR_CLASSIFIER = {
  dimensions: 2,
  kind: 'classification',
  classCount: 3
} as const;
export const LINEAR_CLASSIFIER_WEIGHTS = Float32Array.of(1, 0, -1, 0, 2, 1, 0, 0, 0);
export const TWO_LAYER_REGRESSION = {
  dimensions: 2,
  kind: 'regression',
  bandCount: 2,
  hiddenWidths: [2, 3]
} as const;
export const TWO_LAYER_REGRESSION_WEIGHTS = Float32Array.of(
  1,
  -1,
  2,
  0.5,
  -1,
  1,
  1,
  -2,
  1,
  0.5,
  1,
  -1,
  0,
  1,
  0.5,
  2,
  -1,
  0,
  3,
  -1,
  4,
  0.25,
  -0.75
);
export const FIT_CLASSIFIER = {
  dimensions: 2,
  kind: 'classification',
  classCount: 2,
  hiddenWidths: [2]
} as const;
export const FIT_CLASSIFIER_WEIGHTS = Float32Array.of(
  // Keep each labelled preactivation away from the ReLU kink used by the finite differences.
  0.3,
  -0.2,
  0.15,
  0.35,
  0.35,
  0.7,
  0.25,
  -0.3,
  -0.2,
  0.35,
  0.12,
  -0.08
);
export const FIT_CLASSIFIER_ROWS = Uint32Array.of(5, 0, 1, 2, 3, 99, 1, 0);
export const FIT_CLASSIFIER_TARGETS = Uint32Array.of(1, 0, 0, 1, 1, 0, 0, 9);
export const FIT_REGRESSION = {dimensions: 2, kind: 'regression', bandCount: 2} as const;
export const FIT_REGRESSION_WEIGHTS = Float32Array.of(0.5, -0.2, 0.25, 0.4, 0.1, -0.3);
export const FIT_REGRESSION_ROWS = Uint32Array.of(5, 0, 1, 2, 3, 99, 1);
export const FIT_REGRESSION_TARGETS = Float32Array.of(
  -2,
  1,
  3,
  -1,
  NaN,
  5,
  2,
  3,
  0,
  1,
  -3,
  4,
  1,
  0
);

function getOutputWidth(model: GPURasterEmbeddingHeadModel): number {
  return model.kind === 'classification' ? model.classCount : model.bandCount;
}

/** Float64 row evaluator using independent model offsets and no production kernels or packers. */
function evaluateHead(
  model: GPURasterEmbeddingHeadModel,
  input: number[],
  weights: ArrayLike<number>
) {
  const widths = [...(model.hiddenWidths ?? []), getOutputWidth(model)];
  let values = input;
  let layerOffset = 0;
  for (const [layerIndex, width] of widths.entries()) {
    const current = values;
    const bias = layerOffset + current.length * width;
    values = Array.from({length: width}, (_, channel) => {
      const projected = current.reduce(
        (total, value, feature) => total + value * weights[layerOffset + feature * width + channel],
        weights[bias + channel]
      );
      return layerIndex === widths.length - 1 ? projected : Math.max(projected, 0);
    });
    layerOffset = bias + width;
  }
  return values;
}

function readVector(
  model: GPURasterEmbeddingHeadModel,
  vectors: Float32Array,
  pixel: number,
  validity?: Uint32Array
) {
  if (pixel >= vectors.length / model.dimensions || validity?.[pixel] === 0) return undefined;
  const start = pixel * model.dimensions;
  const row = Array.from(vectors.subarray(start, start + model.dimensions));
  return row.every(Number.isFinite) ? row : undefined;
}

export function inferEmbeddingHeadOnCPU(
  model: GPURasterEmbeddingHeadModel,
  vectors: Float32Array,
  weights: ArrayLike<number>,
  validity?: Uint32Array,
  fitComplete = true
) {
  const complete = fitComplete && Array.from(weights).every(Number.isFinite);
  const width = getOutputWidth(model);
  const bands = Array.from({length: width}, () => [] as number[]);
  const valid: number[] = [];
  const labels: number[] = [];
  for (let pixel = 0; pixel < vectors.length / model.dimensions; pixel++) {
    const row = complete ? readVector(model, vectors, pixel, validity) : undefined;
    const scores = row ? evaluateHead(model, row, weights) : undefined;
    const usable = scores?.every(Number.isFinite);
    valid.push(Number(Boolean(usable)));
    if (!scores || !usable) {
      labels.push(0xffffffff);
      for (const band of bands) band.push(NaN);
    } else if (model.kind === 'classification') {
      const peak = Math.max(...scores);
      const likelihoods = scores.map(score => Math.exp(score - peak));
      const mass = likelihoods.reduce((total, value) => total + value, 0);
      labels.push(scores.indexOf(peak));
      likelihoods.forEach((value, channel) => bands[channel].push(value / mass));
    } else {
      scores.forEach((value, channel) => bands[channel].push(value));
    }
  }
  return {bands, labels, validity: valid, complete: Number(complete)};
}

/** Tiny test-only fit oracle. Central differences estimate gradients of the scalar objective. */
export function fitEmbeddingHeadOnCPU(
  model: GPURasterEmbeddingHeadModel,
  vectors: Float32Array,
  validity: Uint32Array,
  pixelRows: Uint32Array,
  targets: Uint32Array | Float32Array,
  initialWeights: Float32Array,
  maximumIterations: number,
  adam: {learningRate: number; beta1: number; beta2: number; epsilon: number; tolerance: number}
) {
  const {learningRate, beta1, beta2, epsilon, tolerance} = adam;
  const width = getOutputWidth(model);
  const observations = Array.from(pixelRows).flatMap((pixel, index) => {
    const features = readVector(model, vectors, pixel, validity);
    if (!features) return [];
    const expected =
      model.kind === 'classification'
        ? [targets[index]]
        : Array.from(targets.subarray(index * width, (index + 1) * width));
    const usable =
      model.kind === 'classification'
        ? expected[0] >= 0 && expected[0] < width && Number.isInteger(expected[0])
        : expected.every(Number.isFinite);
    return usable ? [{features, expected}] : [];
  });
  const history = Array<number>(maximumIterations + 1).fill(NaN);
  const weights = Array.from(initialWeights);
  const first = weights.map(() => 0);
  const second = weights.map(() => 0);
  const invalidCount = pixelRows.length - observations.length;
  let iterationCount = 0;
  let converged = 0;
  let iterationLimitReached = 0;
  let complete = 0;
  const finish = () => ({
    history,
    weights,
    status: {complete, invalidCount, iterationCount, converged, iterationLimitReached}
  });
  if (!observations.length || !weights.every(Number.isFinite)) return finish();

  function objective() {
    return (
      observations.reduce((sum, {features, expected}) => {
        const scores = evaluateHead(model, features, weights);
        if (model.kind === 'classification') {
          const peak = Math.max(...scores);
          const sumExp = scores.reduce((mass, score) => mass + Math.exp(score - peak), 0);
          return sum + (peak - scores[expected[0]]) + Math.log(sumExp);
        }
        return (
          sum +
          scores.reduce(
            (subtotal, score, channel) => subtotal + (score - expected[channel]) ** 2,
            0
          ) /
            width
        );
      }, 0) / observations.length
    );
  }

  const epsilonDifference = 1e-5;
  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    const loss = objective();
    if (!Number.isFinite(loss)) return finish();
    history[iteration] = loss;
    if (
      iteration > 0 &&
      tolerance > 0 &&
      Math.abs(loss - history[iteration - 1]) <=
        tolerance * Math.max(1, Math.abs(history[iteration - 1]))
    ) {
      complete = 1;
      converged = 1;
      return finish();
    }
    if (iteration === maximumIterations) {
      complete = 1;
      iterationLimitReached = 1;
      return finish();
    }
    const gradients = weights.map((weight, index) => {
      weights[index] = weight + epsilonDifference;
      const plus = objective();
      weights[index] = weight - epsilonDifference;
      const minus = objective();
      weights[index] = weight;
      return (plus - minus) / (2 * epsilonDifference);
    });
    iterationCount++;
    for (const [index, gradient] of gradients.entries()) {
      first[index] = beta1 * first[index] + (1 - beta1) * gradient;
      second[index] = beta2 * second[index] + (1 - beta2) * gradient ** 2;
      const moment = first[index] / (1 - beta1 ** iterationCount);
      const variance = second[index] / (1 - beta2 ** iterationCount);
      weights[index] -= (learningRate * moment) / (Math.sqrt(variance) + epsilon);
    }
  }
  return finish();
}
