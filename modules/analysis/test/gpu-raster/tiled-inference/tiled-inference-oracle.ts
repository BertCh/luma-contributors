// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUTiledInferenceBlend,
  GPUTiledInferenceBounds
} from '../../../src/raster-analysis/tiled-inference/index';

export type OracleOptions = {
  width: number;
  height: number;
  tileWidth: number;
  tileHeight: number;
  halo: number;
  receptiveFieldRadius: number;
  blend: GPUTiledInferenceBlend;
  predictionChannelCount: number;
  outputBounds?: GPUTiledInferenceBounds;
};

function tileStarts(length: number, tileSize: number, stride: number): number[] {
  const starts = [0];
  while (starts[starts.length - 1] + tileSize < length) {
    starts.push(Math.min(length - tileSize, starts[starts.length - 1] + stride));
  }
  return starts;
}

function ramp(mode: GPUTiledInferenceBlend, fraction: number): number {
  switch (mode) {
    case 'none':
      return 1;
    case 'linear':
      return fraction;
    case 'cosine':
      return (1 - Math.cos(Math.PI * fraction)) / 2;
    case 'gaussian':
      return Math.exp(-4 * (1 - fraction) ** 2);
  }
}

/** Brute-force float64 numerator and denominator oracle, independent of the planner and GPU mean. */
export function stitchOnCPU(
  options: OracleOptions,
  predict: (bounds: GPUTiledInferenceBounds, ordinal: number) => ArrayLike<number>
) {
  const {width, height, halo, receptiveFieldRadius, blend, predictionChannelCount} = options;
  const tileWidth = Math.min(width, options.tileWidth);
  const tileHeight = Math.min(height, options.tileHeight);
  const strideX = options.tileWidth - 2 * halo;
  const strideY = options.tileHeight - 2 * halo;
  const [left, top, right, bottom] = options.outputBounds ?? [0, 0, width, height];
  const outputWidth = right - left;
  const cellCount = outputWidth * (bottom - top);
  const tileCellCount = tileWidth * tileHeight;
  const sums = new Float64Array(cellCount * predictionChannelCount);
  const weightSum = new Float64Array(cellCount);
  const guard = Math.min(halo, receptiveFieldRadius);
  let ordinal = 0;
  for (const tileTop of tileStarts(height, tileHeight, strideY)) {
    for (const tileLeft of tileStarts(width, tileWidth, strideX)) {
      const tileRight = tileLeft + tileWidth;
      const tileBottom = tileTop + tileHeight;
      const predictions = predict([tileLeft, tileTop, tileRight, tileBottom], ordinal++);
      for (let row = Math.max(top, tileTop); row < Math.min(bottom, tileBottom); row++) {
        for (let column = Math.max(left, tileLeft); column < Math.min(right, tileRight); column++) {
          const distances = [];
          if (tileLeft !== 0) distances.push(column - tileLeft);
          if (tileRight !== width) distances.push(tileRight - column - 1);
          if (tileTop !== 0) distances.push(row - tileTop);
          if (tileBottom !== height) distances.push(tileBottom - row - 1);
          if (distances.some(distance => distance < guard)) continue;
          const weight = distances.reduce(
            (product, distance) =>
              product * ramp(blend, Math.min(1, (distance + 1 - guard) / (halo + 1 - guard))),
            1
          );
          const tileCell = (row - tileTop) * tileWidth + column - tileLeft;
          const values = Array.from(
            {length: predictionChannelCount},
            (_, channel) => predictions[channel * tileCellCount + tileCell]
          );
          if (!values.every(Number.isFinite)) continue;
          const destination = (row - top) * outputWidth + column - left;
          weightSum[destination] += weight;
          for (const [channel, value] of values.entries()) {
            sums[channel * cellCount + destination] += weight * value;
          }
        }
      }
    }
  }
  const values = new Float32Array(sums.length);
  const validity = new Uint32Array(cellCount);
  const labels = new Uint32Array(cellCount).fill(0xffffffff);
  for (let cell = 0; cell < cellCount; cell++) {
    const weight = weightSum[cell];
    for (let channel = 0; channel < predictionChannelCount; channel++) {
      const offset = channel * cellCount + cell;
      values[offset] = weight ? sums[offset] / weight : NaN;
      if (weight && (!validity[cell] || values[offset] > values[labels[cell] * cellCount + cell])) {
        labels[cell] = channel;
        validity[cell] = 1;
      }
    }
  }
  return {values, weightSum, validity, labels};
}

/** Sum a 3x3 neighborhood with zeros outside the supplied rectangle, emitting sum and negated sum. */
export function convolveOnCPU(
  values: Float32Array,
  width: number,
  bounds: GPUTiledInferenceBounds
): Float32Array {
  const [left, top, right, bottom] = bounds;
  const tileWidth = right - left;
  const cellCount = tileWidth * (bottom - top);
  const prediction = new Float32Array(cellCount * 2);
  for (let row = top; row < bottom; row++) {
    for (let column = left; column < right; column++) {
      let sum = 0;
      for (
        let sourceRow = Math.max(top, row - 1);
        sourceRow < Math.min(bottom, row + 2);
        sourceRow++
      ) {
        for (
          let sourceColumn = Math.max(left, column - 1);
          sourceColumn < Math.min(right, column + 2);
          sourceColumn++
        ) {
          sum += values[sourceRow * width + sourceColumn];
        }
      }
      const index = (row - top) * tileWidth + column - left;
      prediction[index] = sum;
      prediction[cellCount + index] = sum === 0 ? 0 : -sum;
    }
  }
  return prediction;
}
