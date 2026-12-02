// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';

const SOBEL_HORIZONTAL = [
  [-1, 0, 1],
  [-2, 0, 2],
  [-1, 0, 1]
];
const MASK_PURPOSE = 0x4e434131;

export type ReferenceAutomatonOptions = {
  width: number;
  height: number;
  channelCount: number;
  hiddenWidth: number;
  alphaChannel: number;
  modelParameters: Float32Array;
  stepCount: number;
  seed?: number;
  generation?: number;
  updateProbability?: number;
  aliveThreshold?: number;
};

/** Direct reference correlation over a single interleaved cell tensor, with zero padding. */
export function perceiveReference(
  state: Float32Array,
  width: number,
  height: number,
  channelCount: number
): Float32Array {
  const features = new Float32Array(3 * state.length);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      for (let channel = 0; channel < channelCount; channel++) {
        let horizontal = 0;
        let vertical = 0;
        for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
          for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
            const sampleRow = row + rowOffset;
            const sampleColumn = column + columnOffset;
            if (sampleRow < 0 || sampleRow >= height || sampleColumn < 0 || sampleColumn >= width)
              continue;
            const value = state[(sampleRow * width + sampleColumn) * channelCount + channel];
            horizontal += SOBEL_HORIZONTAL[rowOffset + 1][columnOffset + 1] * value;
            vertical += SOBEL_HORIZONTAL[columnOffset + 1][rowOffset + 1] * value;
          }
        }
        const feature = 3 * (cell * channelCount + channel);
        features[feature] = state[cell * channelCount + channel];
        features[feature + 1] = horizontal / 8;
        features[feature + 2] = vertical / 8;
      }
    }
  }
  return features;
}

export function referenceUpdatesCell(
  cell: number,
  generation: number,
  seed: number,
  probability: number
): boolean {
  const [draw] = getPhilox4x32([cell, generation, 0, 0], [seed, MASK_PURPOSE]);
  return draw >>> 8 < Math.ceil(probability * 2 ** 24);
}

/** Scalar dense reference uses binary64 dot products, rounded at the layer boundaries. */
export function stepReference(
  initial: Float32Array,
  options: ReferenceAutomatonOptions
): {state: Float32Array; generation: number; iterationCount: number; complete: number} {
  const {width, height, channelCount, alphaChannel, hiddenWidth, modelParameters, stepCount} =
    options;
  const {seed = 0, updateProbability = 0.5, aliveThreshold = 0.1} = options;
  const threshold = Math.fround(aliveThreshold);
  const cellCount = width * height;
  const featureCount = 3 * channelCount;
  const firstBias = featureCount * hiddenWidth;
  const secondWeights = firstBias + hiddenWidth;
  const secondBias = secondWeights + hiddenWidth * channelCount;
  const isAlive = (state: Float32Array, cell: number) => {
    const row = Math.floor(cell / width);
    const column = cell % width;
    let maximum = -Infinity;
    for (
      let neighborRow = Math.max(row - 1, 0);
      neighborRow <= Math.min(row + 1, height - 1);
      neighborRow++
    ) {
      for (
        let neighborColumn = Math.max(column - 1, 0);
        neighborColumn <= Math.min(column + 1, width - 1);
        neighborColumn++
      ) {
        maximum = Math.max(
          maximum,
          state[(neighborRow * width + neighborColumn) * channelCount + alphaChannel]
        );
      }
    }
    return maximum > threshold;
  };

  let generation = options.generation ?? 0;
  let state = initial.slice();
  let iterationCount = 0;
  steps: for (; iterationCount < stepCount; iterationCount++) {
    const features = perceiveReference(state, width, height, channelCount);
    if (!features.every(Number.isFinite) || !modelParameters.every(Number.isFinite)) break;
    const candidate = new Float32Array(state.length);
    for (let cell = 0; cell < cellCount; cell++) {
      const hidden = new Float32Array(hiddenWidth);
      for (let unit = 0; unit < hiddenWidth; unit++) {
        let sum = 0;
        for (let feature = 0; feature < featureCount; feature++) {
          sum +=
            features[cell * featureCount + feature] * modelParameters[feature * hiddenWidth + unit];
        }
        const preactivation = Math.fround(Math.fround(sum) + modelParameters[firstBias + unit]);
        if (!Number.isFinite(preactivation)) break steps;
        hidden[unit] = Math.max(preactivation, 0);
      }
      const updateCell = referenceUpdatesCell(cell, generation, seed, updateProbability);
      for (let channel = 0; channel < channelCount; channel++) {
        let sum = 0;
        for (let unit = 0; unit < hiddenWidth; unit++) {
          sum += hidden[unit] * modelParameters[secondWeights + unit * channelCount + channel];
        }
        const residual = Math.fround(Math.fround(sum) + modelParameters[secondBias + channel]);
        if (!Number.isFinite(residual)) break steps;
        const offset = cell * channelCount + channel;
        candidate[offset] = updateCell ? state[offset] + residual : state[offset];
      }
    }
    if (!candidate.every(Number.isFinite)) break;
    const next = new Float32Array(state.length);
    for (let cell = 0; cell < cellCount; cell++) {
      if (isAlive(state, cell) && isAlive(candidate, cell)) {
        const start = cell * channelCount;
        next.set(candidate.subarray(start, start + channelCount), start);
      }
    }
    state = next;
    generation = (generation + 1) >>> 0;
  }
  return {state, generation, iterationCount, complete: Number(iterationCount === stepCount)};
}

/** A zero-weight network whose output bias is the requested residual. */
export function makeBiasModel(residual: readonly number[], hiddenWidth = 1): Float32Array {
  const channels = residual.length;
  const biasOffset = hiddenWidth * (4 * channels + 1);
  const model = new Float32Array(biasOffset + channels);
  model.set(residual, biasOffset);
  return model;
}

export function makeIdentityFeatureModel(weight = 1): Float32Array {
  const model = makeBiasModel([0, 0]);
  model[0] = weight; // Channel 0 identity -> one ReLU unit.
  model[7] = 1; // Hidden unit -> channel 0 residual.
  return model;
}

/** Hand-derived from the notebook's normalized SAME stencil and TensorFlow's depthwise layout. */
export function makeNotebookUpdateFixture() {
  const initial = Float32Array.from([0, 1, 2, 2, 3, 4, 4, 5, 6].flatMap(value => [value, 1]));
  // 6 -> 3 -> 2. Hidden values are ReLU(data-x), ReLU(data-y), and ReLU(alpha identity).
  // Output data increments by hidden[0] - 2*hidden[1] + 0.5*hidden[2].
  const modelParameters = makeBiasModel([0, 0], 3);
  modelParameters.set([1, 0, 0], 3);
  modelParameters.set([0, 1, 0], 6);
  modelParameters.set([0, 0, 1], 9);
  modelParameters.set([1, 0, -2, 0, 0.5, 0], 21);
  const options = {
    width: 3,
    height: 3,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 3,
    updateProbability: 1,
    stepCount: 1,
    modelParameters
  };
  const state = Float32Array.from(
    [-5 / 8, -3 / 4, -1 / 4, 1, 1 / 2, 3 / 2, 49 / 8, 25 / 4, 13 / 2].flatMap(value => [value, 1])
  );
  return {initial, options, expected: {state, generation: 1, iterationCount: 1, complete: 1}};
}
