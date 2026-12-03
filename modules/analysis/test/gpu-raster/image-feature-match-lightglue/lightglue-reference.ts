// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_LAYER_COUNT,
  LIGHTGLUE_PROJECTION_WEIGHTS,
  type WeightLayout
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';
import type {GPUImageFeatureMatchLightGlueWeightValues} from '../../../src/raster-analysis/image-feature-match-lightglue/lightglue-safetensors';
import type {AlikedReference} from './aliked-reference';

type Features = Pick<AlikedReference, 'coordinates' | 'descriptors' | 'validity'> & {
  width: number;
  height: number;
};
type Pair = {leftRow: number; rightRow: number; score: number};
type Tokens = {rows: number[]; values: Float32Array};
const DIMENSIONS = 256;
const HEAD_DIMENSIONS = 64;

export function sigmoid(value: number) {
  return 1 / (1 + Math.exp(-value));
}

export function rotateLightGluePair(even: number, odd: number, phase: number) {
  return [
    even * Math.cos(phase) - odd * Math.sin(phase),
    odd * Math.cos(phase) + even * Math.sin(phase)
  ];
}

function gelu(value: number) {
  // Rigi CPU's complementary error-function approximation.
  const x = value / Math.SQRT2;
  const absolute = Math.abs(x);
  const inverse = 1 / (1 + 0.5 * absolute);
  const polynomial = [
    0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418,
    0.37409196, 1.00002368
  ].reduce((sum, coefficient) => coefficient + inverse * sum);
  const complement = inverse * Math.exp(-(absolute ** 2) - 1.26551223 + inverse * polynomial);
  return 0.5 * value * (x < 0 ? complement : 2 - complement);
}

function parameters(weights: Float32Array, layout: WeightLayout) {
  return (name: string) => {
    const {offset, length} = layout.get(name);
    return weights.subarray(offset, offset + length);
  };
}

function project(
  source: Float32Array,
  rows: number,
  weight: Float32Array,
  bias: Float32Array,
  transposed = false
) {
  const inputs = weight.length / bias.length;
  const columns = bias.length;
  const output = new Float32Array(rows * columns);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      let value = bias[column];
      for (let channel = 0; channel < inputs; channel++) {
        value +=
          source[row * inputs + channel] *
          weight[transposed ? channel * columns + column : column * inputs + channel];
      }
      output[row * columns + column] = value;
    }
  }
  return output;
}

/** Batched dense CPU attention port, with separate softmax and weighted-value accumulation. */
function attention(
  query: Float32Array,
  queryCount: number,
  key: Float32Array,
  keyCount: number,
  value: Float32Array,
  stride: number,
  keyOffset = 0,
  valueOffset = 0
) {
  const context = new Float32Array(queryCount * DIMENSIONS);
  for (let head = 0; head < DIMENSIONS; head += HEAD_DIMENSIONS) {
    for (let row = 0; row < queryCount; row++) {
      const weights = new Float64Array(keyCount);
      let maximum = -Infinity;
      for (let column = 0; column < keyCount; column++) {
        let similarity = 0;
        for (let component = head; component < head + HEAD_DIMENSIONS; component++) {
          similarity +=
            query[row * stride + component] * key[column * stride + keyOffset + component];
        }
        weights[column] = similarity / Math.sqrt(HEAD_DIMENSIONS);
        maximum = Math.max(maximum, weights[column]);
      }
      let total = 0;
      for (let column = 0; column < keyCount; column++) {
        weights[column] = Math.exp(weights[column] - maximum);
        total += weights[column];
      }
      for (let component = head; component < head + HEAD_DIMENSIONS; component++) {
        let result = 0;
        for (let column = 0; column < keyCount; column++) {
          result += weights[column] * value[column * stride + valueOffset + component];
        }
        context[row * DIMENSIONS + component] = result / total;
      }
    }
  }
  return context;
}

/** Dual-softmax confidence followed by original-row mutual filtering, as in Rigi. */
export function filterLightGlueAssignments(
  similarity: Float32Array,
  firstMatch: Float32Array,
  secondMatch: Float32Array,
  firstRows: readonly number[],
  secondRows: readonly number[],
  threshold: number
): Pair[] {
  const firstCount = firstRows.length;
  const secondCount = secondRows.length;
  if (!firstCount || !secondCount) return [];
  function logSum(values: number[]) {
    const maximum = Math.max(...values);
    const logShiftedSum = Math.log(
      values.reduce((total, value) => total + Math.exp(value - maximum), 0)
    );
    return {maximum, logShiftedSum};
  }
  const rowNorm = firstRows.map((_, row) =>
    logSum(secondRows.map((_, column) => similarity[row * secondCount + column]))
  );
  const columnNorm = secondRows.map((_, column) =>
    logSum(firstRows.map((_, row) => similarity[row * secondCount + column]))
  );
  function logMatchability(value: number) {
    return Math.min(value, 0) - Math.log1p(Math.exp(-Math.abs(value)));
  }
  const scores = similarity.map((value, index) => {
    const row = Math.floor(index / secondCount);
    const column = index % secondCount;
    return (
      value -
      rowNorm[row].maximum -
      rowNorm[row].logShiftedSum +
      (value - columnNorm[column].maximum - columnNorm[column].logShiftedSum) +
      logMatchability(firstMatch[row]) +
      logMatchability(secondMatch[column])
    );
  });
  function best(rows: readonly number[], score: (index: number) => number) {
    return rows.reduce(
      (winner, original, index) =>
        score(index) > score(winner) || (score(index) === score(winner) && original < rows[winner])
          ? index
          : winner,
      0
    );
  }
  const firstBest = firstRows.map((_, row) =>
    best(secondRows, column => scores[row * secondCount + column])
  );
  const secondBest = secondRows.map((_, column) =>
    best(firstRows, row => scores[row * secondCount + column])
  );
  return firstBest
    .flatMap((column, row) => {
      const score = Math.exp(scores[row * secondCount + column]);
      return secondBest[column] === row && score > threshold
        ? [{leftRow: firstRows[row], rightRow: secondRows[column], score}]
        : [];
    })
    .sort((first, second) => first.leftRow - second.leftRow);
}

/** Compare the confidence fraction at the GPU's float32 precision, strictly above the threshold. */
export function lightGlueDepthConverged(
  unconfident: number,
  originalCount: number,
  threshold: number
) {
  const unconfidentFraction = Math.fround(Math.fround(unconfident) / Math.fround(originalCount));
  return Math.fround(1 - unconfidentFraction) > Math.fround(threshold);
}

/** Eager CPU port. Pruning physically gathers kept rows, preserving their original order. */
export function matchLightGlueOnCPU(
  images: readonly [Features, Features],
  weights: GPUImageFeatureMatchLightGlueWeightValues,
  thresholds: Float32Array
) {
  const {layers} = weights;
  const projection = parameters(weights.projection, LIGHTGLUE_PROJECTION_WEIGHTS);
  const assignment = parameters(weights.assignment, LIGHTGLUE_ASSIGNMENT_WEIGHTS);
  const trace: Record<string, Float32Array> = {};
  const [matchThreshold, depthConfidence, widthConfidence] = thresholds.subarray(1);
  const sides = [0, 1] as const;
  const getRows = (values: Float32Array, rows: readonly number[], width: number) => {
    const result = new Float32Array(rows.length * width);
    rows.forEach((row, index) =>
      result.set(values.subarray(row * width, (row + 1) * width), index * width)
    );
    return result;
  };
  let tokens = images.map(image => {
    const rows = Array.from(image.validity.keys()).filter(row => image.validity[row] !== 0);
    return {
      rows,
      values: project(
        getRows(image.descriptors, rows, 128),
        rows.length,
        projection('input_proj.weight'),
        projection('input_proj.bias'),
        true
      )
    };
  });
  const originalCount = tokens[0].rows.length + tokens[1].rows.length;
  let iterationCount = 0;
  let converged = tokens.some(side => !side.rows.length);
  for (const [layer, shard] of layers.entries()) {
    if (converged) break;
    const read = parameters(shard, LIGHTGLUE_LAYER_WEIGHTS[layer]);
    const selfName = `transformers.${layer}.self_attn`;
    const crossName = `transformers.${layer}.cross_attn`;
    const modelProject = (name: string, source: Float32Array, rows: number) =>
      project(source, rows, read(`${name}.weight`), read(`${name}.bias`));
    function feedForward(
      side: number,
      stage: string,
      name: string,
      source: Tokens,
      message: Float32Array
    ) {
      const combined = new Float32Array(source.rows.length * DIMENSIONS * 2);
      for (const row of source.rows.keys()) {
        combined.set(
          source.values.subarray(row * DIMENSIONS, (row + 1) * DIMENSIONS),
          row * DIMENSIONS * 2
        );
        combined.set(
          message.subarray(row * DIMENSIONS, (row + 1) * DIMENSIONS),
          (2 * row + 1) * DIMENSIONS
        );
      }
      const hidden = modelProject(`${name}.ffn.0`, combined, source.rows.length);
      const scales = read(`${name}.ffn.1.weight`);
      const shift = read(`${name}.ffn.1.bias`);
      for (const row of source.rows.keys()) {
        const values = hidden.subarray(row * 512, (row + 1) * 512);
        const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
        const variance =
          values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
        for (let column = 0; column < values.length; column++) {
          values[column] = gelu(
            ((values[column] - mean) * scales[column]) / Math.sqrt(variance + 1e-5) + shift[column]
          );
        }
      }
      trace[`layer-${layer}-${stage}-gelu-${side}`] = hidden;
      const delta = modelProject(`${name}.ffn.3`, hidden, source.rows.length);
      return {rows: source.rows, values: source.values.map((value, index) => value + delta[index])};
    }
    const self = tokens.map((token, side) => {
      const {rows, values} = token;
      const image = images[side];
      const fourier = projection('posenc.Wr.weight');
      const qkv = modelProject(`${selfName}.Wqkv`, values, rows.length);
      for (const [row, original] of rows.entries()) {
        const scale = Math.max(image.width, image.height) / 2;
        const x = (image.coordinates[original * 2] - image.width / 2) / scale;
        const y = (image.coordinates[original * 2 + 1] - image.height / 2) / scale;
        for (let component = 0; component < DIMENSIONS * 2; component += 2) {
          const phaseIndex = component % HEAD_DIMENSIONS;
          const phase = x * fourier[phaseIndex] + y * fourier[phaseIndex + 1];
          const offset = row * DIMENSIONS * 3 + component;
          qkv.set(rotateLightGluePair(qkv[offset], qkv[offset + 1], phase), offset);
        }
      }
      trace[`layer-${layer}-rotary-${side}`] = qkv;
      const context = attention(
        qkv,
        rows.length,
        qkv,
        rows.length,
        qkv,
        DIMENSIONS * 3,
        DIMENSIONS,
        DIMENSIONS * 2
      );
      trace[`layer-${layer}-self-context-${side}`] = context;
      return feedForward(
        side,
        'self',
        selfName,
        token,
        modelProject(`${selfName}.out_proj`, context, rows.length)
      );
    });
    const keys = self.map(token =>
      modelProject(`${crossName}.to_qk`, token.values, token.rows.length)
    );
    const values = self.map(token =>
      modelProject(`${crossName}.to_v`, token.values, token.rows.length)
    );
    tokens = sides.map(side => {
      const other = 1 - side;
      const rows = self[side].rows.length;
      const context = attention(
        keys[side],
        rows,
        keys[other],
        self[other].rows.length,
        values[other],
        DIMENSIONS
      );
      trace[`layer-${layer}-cross-context-${side}`] = context;
      return feedForward(
        side,
        'cross',
        crossName,
        self[side],
        modelProject(`${crossName}.to_out`, context, rows)
      );
    });
    iterationCount++;
    if (iterationCount === LIGHTGLUE_LAYER_COUNT) {
      converged = true;
      break;
    }
    const confidence = tokens.map(token =>
      modelProject(`token_confidence.${layer}.token.0`, token.values, token.rows.length).map(
        sigmoid
      )
    );
    const limit = Math.fround(0.8 + 0.1 * Math.exp((-4 * layer) / 9));
    const uncertain = confidence.reduce(
      (sum, side) => sum + side.filter(value => value < limit).length,
      0
    );
    if (lightGlueDepthConverged(uncertain, originalCount, depthConfidence)) {
      converged = true;
      break;
    }
    if (iterationCount === layers.length) break;
    const head = `log_assignment.${layer}.matchability`;
    tokens = tokens.map((token, side) => {
      const matchable = project(
        token.values,
        token.rows.length,
        assignment(`${head}.weight`),
        assignment(`${head}.bias`)
      );
      const keep = token.rows
        .map((_, index) => index)
        .filter(
          index =>
            widthConfidence >= 1 ||
            confidence[side][index] <= limit ||
            sigmoid(matchable[index]) > 1 - widthConfidence
        );
      return {
        rows: keep.map(index => token.rows[index]),
        values: getRows(token.values, keep, DIMENSIONS)
      };
    });
    converged = tokens.some(side => !side.rows.length);
  }
  let pairs: Pair[] = [];
  if (iterationCount > 0 && tokens.every(side => side.rows.length)) {
    const head = `log_assignment.${iterationCount - 1}`;
    const projections = tokens.map(token =>
      project(
        token.values,
        token.rows.length,
        assignment(`${head}.final_proj.weight`),
        assignment(`${head}.final_proj.bias`)
      ).map(value => value * DIMENSIONS ** -0.25)
    );
    const matchable = tokens.map(token =>
      project(
        token.values,
        token.rows.length,
        assignment(`${head}.matchability.weight`),
        assignment(`${head}.matchability.bias`)
      )
    );
    const width = tokens[1].rows.length;
    const similarity = new Float32Array(tokens[0].rows.length * width);
    for (let index = 0; index < similarity.length; index++) {
      const row = Math.floor(index / width);
      const column = index % width;
      let dot = 0;
      for (let component = 0; component < DIMENSIONS; component++) {
        dot +=
          projections[0][row * DIMENSIONS + component] *
          projections[1][column * DIMENSIONS + component];
      }
      similarity[index] = dot;
    }
    pairs = filterLightGlueAssignments(
      similarity,
      matchable[0],
      matchable[1],
      tokens[0].rows,
      tokens[1].rows,
      matchThreshold
    );
  }
  return {
    pairs,
    trace,
    iterationCount,
    converged,
    iterationLimitReached: !converged,
    activeRows: tokens.map(token => token.rows)
  };
}
