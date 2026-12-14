// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../../threshold';
import {yieldPointWork} from '../points-grid';
import {getGrid, rasterResult, type RasterGrid} from '../raster-grid';
import type {ToolImplementation} from '../types';
import {getNoDataValue, packRasterBand, RASTER_BATCH_SIZE} from './cp-1-raster';

const OPERATIONS = {
  normalizedDifference(first, second) {
    const total = Math.fround(first + second);
    return total === 0 ? NaN : Math.fround(first - second) / total;
  },
  subtract: (first, second) => first - second,
  divide: (first, second) => (second === 0 ? NaN : first / second),
  multiply: (first, second) => first * second,
  add: (first, second) => first + second,
  absoluteDifference: (first, second) => Math.abs(first - second),
  minimum: Math.min,
  maximum: Math.max
} satisfies Record<string, (first: number, second: number) => number>;

function median3x3(data: Float32Array, {width, height}: RasterGrid, index: number) {
  if (!Number.isFinite(data[index])) return NaN;
  const row = Math.floor(index / width);
  const column = index % width;
  const neighbors: number[] = [];
  for (let vertical = -1; vertical <= 1; vertical++) {
    const neighborRow = Math.max(0, Math.min(row + vertical, height - 1));
    for (let horizontal = -1; horizontal <= 1; horizontal++) {
      const neighborColumn = Math.max(0, Math.min(column + horizontal, width - 1));
      const value = data[neighborRow * width + neighborColumn];
      if (Number.isFinite(value)) neighbors.push(value);
    }
  }
  neighbors.sort((first, second) => first - second);
  return neighbors[Math.floor(neighbors.length / 2)];
}

const bandMath: ToolImplementation = {
  async run(input) {
    input.signal.throwIfAborted();
    const {values} = input;
    const operation = values['operation'] as keyof typeof OPERATIONS;
    if (!Object.hasOwn(OPERATIONS, operation)) throw new Error('Choose a valid raster operation.');
    const calculate = OPERATIONS[operation];
    const grid = getGrid(input);
    const noDataValue = getNoDataValue(input);
    const first = packRasterBand(input, grid, 'field', noDataValue);
    const second = packRasterBand(input, grid, 'second', noDataValue);
    const useMedian = Boolean(values['median']);
    const classify = Boolean(values['classify']);
    const threshold = Number(values['threshold']);
    const stageCount = 1 + Number(useMedian) + Number(classify);
    const size = grid.rows.length;
    let data = new Float32Array(size);
    for (let index = 0; index < size; index++) {
      if (index % RASTER_BATCH_SIZE === 0)
        await yieldPointWork(input, index / size / stageCount, 'Calculating band values');
      data[index] = calculate(first[index], second[index]);
    }
    if (useMedian) {
      const filtered = new Float32Array(size);
      for (let index = 0; index < size; index++) {
        if (index % RASTER_BATCH_SIZE === 0)
          await yieldPointWork(input, (1 + index / size) / stageCount, 'Filtering band values');
        filtered[index] = median3x3(data, grid, index);
      }
      data = filtered;
    }
    if (classify) {
      for (let index = 0; index < size; index++) {
        if (index % RASTER_BATCH_SIZE === 0)
          await yieldPointWork(
            input,
            (stageCount - 1 + index / size) / stageCount,
            'Classifying band values'
          );
        if (!Number.isNaN(data[index]))
          data[index] = Number(compareWithThreshold(data[index], '>', threshold));
      }
    }
    const field = classify
      ? 'Mask'
      : operation === 'normalizedDifference'
        ? 'Normalized difference'
        : 'Band result';
    const detail =
      operation +
      ' · ' +
      values['field'] +
      ' and ' +
      values['second'] +
      (useMedian ? ' · median 3 × 3' : '') +
      (classify ? ' · above ' + values['threshold'] : '');
    const dataset = rasterResult(
      input,
      grid,
      field,
      field,
      {[field]: data},
      detail,
      classify ? 'Ocean' : 'Viridis'
    );
    input.progress?.(1, 'Calculated band result');
    return dataset;
  }
};

export default bandMath;
