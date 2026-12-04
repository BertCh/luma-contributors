// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {DFineObjectDetectionHeadWeightLayout} from '../../../src/raster-analysis/object-detection/dfine/dfine-head-parameters';

const LOG_TWO = Math.fround(Math.log(2));
const QUALITY_BIAS = Math.fround(-0.22);
const QUERY_COUNT = 300;
const BIN_COUNT = 33;

export const DFINE_TEST_GRID: GPURasterMetadata = {
  width: 640,
  height: 640,
  pixelInterpretation: 'point',
  affine: [2, 0.5, 100, -0.25, -3, 500]
};

export const DFINE_COLLAPSED_WORLD_GRID: GPURasterMetadata = {
  ...DFINE_TEST_GRID,
  affine: [0.00025, 0, 6000000, 0, 1, 0]
};

export function makeDFineHeadInputs(hiddenWidth: number) {
  const decoderQueries = Array.from({length: 3}, () => new Float32Array(QUERY_COUNT * hiddenWidth));
  const referenceBoxes = new Float32Array(QUERY_COUNT * 4);
  for (let queryIndex = 0; queryIndex < QUERY_COUNT; queryIndex++) {
    referenceBoxes.set([0.5, 0.5, 0.25, 0.25], queryIndex * 4);
  }
  referenceBoxes.set([0.5, 0.125, 0.5, 0.25]);
  referenceBoxes.set([1, 0.5, 0.25, 0.25], 4);
  referenceBoxes.set([0.25, 0.75, 0.25, 0.25], 299 * 4);
  for (const [queryIndex, signals] of [
    [0, [2, -1, 3]],
    [1, [6, -1, -1]],
    [299, [-2, 0, 1]]
  ] as const) {
    signals.forEach((signal, layerIndex) => {
      decoderQueries[layerIndex][queryIndex * hiddenWidth] = signal;
    });
  }
  for (const [queryIndex, classSignal] of [
    [0, 2],
    [1, 3],
    [299, 2.5]
  ]) {
    decoderQueries[2][(queryIndex + 1) * hiddenWidth - 1] = classSignal;
  }
  return {decoderQueries, referenceBoxes, scoreBiases: [-4, -5], qualityGain: 1};
}

export function makeSaturatedDFineHeadInputs(hiddenWidth: number) {
  const inputs = makeDFineHeadInputs(hiddenWidth);
  inputs.decoderQueries[2][hiddenWidth - 1] = 8;
  inputs.decoderQueries[2][2 * hiddenWidth - 1] = 0;
  inputs.decoderQueries[2][QUERY_COUNT * hiddenWidth - 1] = 9;
  inputs.qualityGain = 0;
  return inputs;
}

export function makeDFineHeadWeights(
  layout: DFineObjectDetectionHeadWeightLayout,
  hiddenWidth: number,
  {
    scoreBiases,
    qualityGain
  }: Pick<ReturnType<typeof makeDFineHeadInputs>, 'scoreBiases' | 'qualityGain'>
): Float32Array[] {
  const weights = layout.bufferLengths.map(length => new Float32Array(length));
  const set = (name: string, word: number, value: number) => {
    const {buffer, offset} = layout.tensors[name];
    weights[buffer][offset + word] = value;
  };
  for (const name of ['pre_bbox_head', 'dec_bbox_head.0', 'dec_bbox_head.1', 'dec_bbox_head.2']) {
    set(`${name}.layers.0.weight`, 0, 1);
    // Route the activation through a different channel and a nonzero bias in layer two.
    set(`${name}.layers.1.weight`, 1, 1);
    set(`${name}.layers.1.bias`, 1, 1);
  }
  const setProjection = (name: string, outputWidth: number, column: number, slope: number) => {
    set(`${name}.layers.2.weight`, outputWidth + column, slope);
    // Cancel the hidden offset in the intended path. Bypassing the second hidden layer
    // reads a different channel and leaves the offset uncanceled.
    set(`${name}.layers.2.bias`, column, -slope);
  };
  const cornerWidth = 4 * BIN_COUNT;
  set('pre_bbox_head.layers.0.bias', 0, -1);
  setProjection('pre_bbox_head', 4, 0, LOG_TWO);
  setProjection('dec_bbox_head.0', cornerWidth, 0, LOG_TWO);
  set('dec_bbox_head.0.layers.2.bias', 3 * BIN_COUNT + 31, LOG_TWO);
  setProjection('dec_bbox_head.1', cornerWidth, 0, LOG_TWO);
  setProjection('dec_bbox_head.1', cornerWidth, BIN_COUNT + 32, LOG_TWO);
  for (const [binIndex, slope] of [
    [24, 2],
    [32, 1.5],
    [16, 1],
    [1, 0.5]
  ]) {
    setProjection('dec_bbox_head.2', cornerWidth, 2 * BIN_COUNT + binIndex, slope * LOG_TWO);
  }
  set('dec_score_head.2.weight', (hiddenWidth - 1) * 2, 3);
  set('dec_score_head.2.weight', (hiddenWidth - 1) * 2 + 1, 2);
  set('dec_score_head.2.bias', 0, scoreBiases[0]);
  set('dec_score_head.2.bias', 1, scoreBiases[1]);
  const quality = 'decoder.lqe_layers.2.reg_conf';
  set(`${quality}.layers.0.weight`, 0, 4);
  set(`${quality}.layers.0.weight`, 18 * 64, 2);
  [-0.5, 0.25, 0.5, 0.75, 1].forEach((coefficient, feature) => {
    set(`${quality}.layers.0.weight`, (10 + feature) * 64, coefficient);
  });
  set(`${quality}.layers.0.bias`, 0, QUALITY_BIAS);
  set(`${quality}.layers.1.weight`, 0, qualityGain);
  return weights;
}

/** The projection sums to zero, so only the excess mass at the elevated bins contributes. */
function integrateSparseDistribution(peaks: readonly (readonly [number, number])[]) {
  const masses = peaks.map(([, logit]) => Math.exp(logit));
  const total = masses.reduce((sum, mass) => sum + mass, BIN_COUNT - peaks.length);
  const moment = peaks.reduce(
    (sum, [projection], index) => sum + (masses[index] - 1) * projection,
    0
  );
  const top = [...masses, 1, 1, 1, 1]
    .sort((first, second) => second - first)
    .slice(0, 4)
    .map(mass => mass / total);
  return {
    distance: moment / total,
    top,
    meanTopFour: top.reduce((sum, value) => sum + value, 0) / 4
  };
}

function publicationScore(logit: number): number {
  const tail = Math.fround(Math.exp(-Math.abs(Math.fround(logit))));
  return Math.fround((logit >= 0 ? 1 : tail) / Math.fround(1 + tail));
}

export function referenceDFineHeadQuery(
  inputs: ReturnType<typeof makeDFineHeadInputs>,
  hiddenWidth: number,
  queryIndex: number
) {
  const queryWord = queryIndex * hiddenWidth;
  const [first, second, third] = inputs.decoderQueries.map(values => values[queryWord]);
  const referenceWord = 4 * queryIndex;
  const reference = inputs.referenceBoxes.subarray(referenceWord, referenceWord + 4);
  // The final projection bias cancels the second hidden bias in the sparse test MLPs.
  const left = integrateSparseDistribution([
    [-4, LOG_TWO * (Math.max(first, 0) + Math.max(first + second, 0))]
  ]);
  const top = integrateSparseDistribution([[4, LOG_TWO * Math.max(second + first, 0)]]);
  const rightSignal = LOG_TWO * Math.max(third + second, 0);
  const right = integrateSparseDistribution([
    [3 ** (8 / 15) - 1, 2 * rightSignal],
    [4, 1.5 * rightSignal],
    [0, rightSignal],
    [-2, 0.5 * rightSignal]
  ]);
  const bottom = integrateSparseDistribution([[2, LOG_TWO]]);
  const [highest, next, thirdHighest, fourth] = right.top;
  const quality =
    inputs.qualityGain *
    Math.max(
      0,
      4 * left.top[0] +
        2 * bottom.top[3] +
        right.meanTopFour +
        QUALITY_BIAS -
        0.5 * highest +
        0.25 * next +
        0.5 * thirdHighest +
        0.75 * fourth
    );
  const classSignal = inputs.decoderQueries[2][queryWord + hiddenWidth - 1];
  const logits = [
    3 * classSignal + inputs.scoreBiases[0] + quality,
    2 * classSignal + inputs.scoreBiases[1] + quality
  ];
  const scores = logits.map(publicationScore);
  if (!reference.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
    return {scores, logits, edges: undefined};
  }
  // Applying the pre-box delta in odds space is equivalent to refining the log odds.
  const [centerX, centerY, width, height] = reference;
  const oddsFactor = Math.exp(LOG_TWO * Math.max(first - 1, 0));
  const refineCenter = (probability: number, factor: number) => {
    const numerator = Math.max(probability, 1e-5) * factor;
    return numerator / (Math.max(1 - probability, 1e-5) + numerator);
  };
  const nominalX = refineCenter(centerX, oddsFactor);
  const nominalY = refineCenter(centerY, 1);
  const nominalWidth = refineCenter(width, 1);
  const nominalHeight = refineCenter(height, 1);
  const edges = [
    nominalX - nominalWidth * (0.5 + left.distance / 4),
    nominalY - nominalHeight * (0.5 + top.distance / 4),
    nominalX + nominalWidth * (0.5 + right.distance / 4),
    nominalY + nominalHeight * (0.5 + bottom.distance / 4)
  ];
  return {edges, scores, logits};
}

export function referenceDFineHead(
  inputs: ReturnType<typeof makeDFineHeadInputs>,
  hiddenWidth: number,
  grid: GPURasterMetadata,
  threshold: number,
  capacity: number
) {
  const round = Math.fround;
  const affine = grid.affine.map(round);
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const determinant = round(round(columnX * rowY) - round(rowX * columnY));
  const packedThreshold = round(threshold);
  if (
    !(packedThreshold >= 0 && packedThreshold <= 1) ||
    !affine.every(Number.isFinite) ||
    !Number.isFinite(determinant) ||
    determinant === 0 ||
    !inputs.scoreBiases.every(Number.isFinite)
  ) {
    return {
      rows: [],
      status: {count: 0, requiredCount: 0, overflow: 0, invalidCount: 0, complete: 0}
    };
  }
  let invalidCount = 0;
  const candidates = Array.from({length: QUERY_COUNT}, (_, queryId) => {
    const {edges, scores} = referenceDFineHeadQuery(inputs, hiddenWidth, queryId);
    let box: number[] | undefined;
    let pixelBox: number[] | undefined;
    if (!edges || !edges.every(Number.isFinite) || edges[0] >= edges[2] || edges[1] >= edges[3]) {
      invalidCount++;
    } else {
      const [left, top, right, bottom] = edges.map(edge => Math.max(0, Math.min(1, round(edge))));
      if (left < right && top < bottom) {
        const pixelLeft = round(left * grid.width);
        const pixelTop = round(top * grid.height);
        const pixelRight = round(right * grid.width);
        const pixelBottom = round(bottom * grid.height);
        const pixelShift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
        // Enumerate the corners using the float32 precision and addition order of publication.
        const corners = [pixelLeft, pixelRight].flatMap(column =>
          [pixelTop, pixelBottom].map(row => {
            const pixelColumn = round(column - pixelShift);
            const pixelRow = round(row - pixelShift);
            return [
              round(round(originX + round(columnX * pixelColumn)) + round(rowX * pixelRow)),
              round(round(originY + round(columnY * pixelColumn)) + round(rowY * pixelRow))
            ];
          })
        );
        const columns = corners.map(corner => corner[0]);
        const rows = corners.map(corner => corner[1]);
        const bounds = [
          Math.min(...columns),
          Math.min(...rows),
          Math.max(...columns),
          Math.max(...rows)
        ];
        if (bounds.every(Number.isFinite) && bounds[0] < bounds[2] && bounds[1] < bounds[3]) {
          box = bounds;
          pixelBox = [pixelLeft, pixelTop, pixelRight, pixelBottom];
        } else {
          invalidCount++;
        }
      }
    }
    return scores.map((score, classId) => ({score, classId, queryId, box, pixelBox}));
  }).flat();
  candidates.sort(
    (first, second) =>
      second.score - first.score || first.queryId - second.queryId || first.classId - second.classId
  );
  const accepted = candidates
    .slice(0, QUERY_COUNT)
    .filter(candidate => candidate.box && candidate.score > packedThreshold);
  const count = Math.min(accepted.length, capacity);
  const overflow = Number(accepted.length > capacity);
  return {
    rows: accepted.slice(0, count),
    status: {
      count,
      requiredCount: accepted.length,
      overflow,
      invalidCount,
      complete: Number(overflow === 0 && invalidCount === 0)
    }
  };
}
