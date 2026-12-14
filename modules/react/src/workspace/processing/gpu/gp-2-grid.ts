// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGroupStatisticsMaximumGroupCount,
  GPUGroupStatistics
} from '@luma-contributors/analysis/dataframe-analysis';
import type {GPUSpatialWeights} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Buffer, Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {cellIndex, type Observation, type PointGrid} from '../points-grid';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {bind, checkColumnCapacity, type ColumnGraph} from './column-graph';
import {checkStatusWord, readUint32Buffer} from './pack';

const MAXIMUM_SELECTED_ROWS = 100_000;
const MAXIMUM_CELLS = 96 ** 2;
const MAXIMUM_PAIRS = 8 * MAXIMUM_CELLS;

export type PointGridToolRun = ToolRun & {
  outputLimits?: Parameters<typeof createWorkflowBudget>[0];
};

export function checkPointGridOutput(
  {outputLimits}: PointGridToolRun,
  cells: number,
  featureFields: number,
  report?: {rows: number; fields: number}
) {
  if (!outputLimits) return;
  const reportRows = report?.rows ?? 0;
  const outputRows = cells + reportRows;
  // Match measureWorkflowOutput: property and column slots for features, property slots for reports.
  const outputCells = outputRows + 2 * cells * featureFields + reportRows * (report?.fields ?? 0);
  createWorkflowBudget(outputLimits).check(outputRows, outputCells);
}

export function checkPointRowLimit(count: number) {
  if (count > MAXIMUM_SELECTED_ROWS)
    throw new Error(
      'Point grid exceeds the 100,000 selected-row limit. Filter the input or choose CPU.'
    );
}

export function getGridPairCount({width, height}: PointGrid, diagonal: boolean) {
  return (
    2 * ((width - 1) * height + (height - 1) * width) +
    (diagonal ? 4 * (width - 1) * (height - 1) : 0)
  );
}

export function checkPointGridCapacity(
  device: Device,
  operation: string,
  grid: PointGrid,
  rows: number,
  groups: number,
  pairs = 0
) {
  checkColumnCapacity(device, operation, grid.size, MAXIMUM_CELLS, 0, 0, 'grid cells');
  checkColumnCapacity(device, operation, pairs, MAXIMUM_PAIRS, 0, 0, 'directed neighbor pairs');
  checkColumnCapacity(
    device,
    operation,
    groups,
    getGPUGroupStatisticsMaximumGroupCount(device),
    Math.max(16 * groups, 8 * rows, 4 * pairs),
    256 * (rows + groups) + 128 * grid.size + 16 * pairs,
    'dense groups'
  );
}

/** Preserve the CPU's exact double-precision edge ownership when assigning input keys. */
export function packCellKeys(grid: PointGrid, observations: readonly Observation[]) {
  return Uint32Array.from(observations, item => cellIndex(grid, item.point));
}

export function packPointValues(observations: readonly Observation[]) {
  return Float32Array.from(observations, ({value}) => {
    const rounded = Math.fround(value);
    if (!Number.isFinite(rounded) || (rounded === 0 && value !== 0))
      throw new Error('An observation exceeds the supported float32 range. Choose the CPU engine.');
    return rounded;
  });
}

export function packGridWeights(grid: PointGrid, diagonal: boolean) {
  const {width, height, size} = grid;
  const offsets = new Uint32Array(size + 1);
  const neighbors = new Uint32Array(getGridPairCount(grid, diagonal));
  let pair = 0;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      for (
        let vertical = Math.max(0, row - 1);
        vertical <= Math.min(height - 1, row + 1);
        vertical++
      ) {
        for (
          let horizontal = Math.max(0, column - 1);
          horizontal <= Math.min(width - 1, column + 1);
          horizontal++
        ) {
          if (vertical === row && horizontal === column) continue;
          if (!diagonal && vertical !== row && horizontal !== column) continue;
          neighbors[pair++] = vertical * width + horizontal;
        }
      }
      offsets[cell + 1] = pair;
    }
  }
  return {offsets, neighbors, weights: new Float32Array(pair).fill(1)};
}

export function bindGridWeights(
  {graph, storage}: ColumnGraph,
  grid: PointGrid,
  diagonal: boolean
): GPUSpatialWeights {
  const {offsets, neighbors, weights} = packGridWeights(grid, diagonal);
  return {
    offsets: bind(graph, storage('neighbor-offsets', offsets), 'uint32'),
    neighbors: bind(graph, storage('neighbor-rows', neighbors), 'uint32'),
    weights: bind(graph, storage('neighbor-weights', weights), 'float32')
  };
}

export function addDensePointGroups(
  {graph, storage}: ColumnGraph,
  id: string,
  keys: Uint32Array,
  keyCount: number,
  measure?: {values: Float32Array; statistic: 'sum' | 'mean'}
) {
  const counts = storage(id + '-counts', keyCount);
  const countView = bind(graph, counts, 'uint32');
  const measured = measure && storage(id + '-measure', keyCount);
  const measureView = measured && bind(graph, measured, 'float32');
  const overflow = storage(id + '-overflow', 1);
  const count = storage(id + '-count', 1);
  const required = storage(id + '-required', 1);
  graph.add(
    new GPUGroupStatistics({
      id,
      keys: bind(graph, storage(id + '-keys', keys), 'uint32'),
      keyCount,
      scaleMode: 'per-group',
      columns:
        measure && measureView
          ? [
              {
                values: bind(graph, storage(id + '-values', measure.values), 'float32'),
                statistics: [measure.statistic],
                output: {[measure.statistic]: measureView}
              }
            ]
          : [],
      output: {
        keys: createTransientView(graph, id + '-group-keys', 'uint32', keyCount),
        rowCount: countView,
        status: {
          count: bind(graph, count, 'uint32'),
          requiredCount: bind(graph, required, 'uint32'),
          overflow: bind(graph, overflow, 'uint32')
        }
      }
    })
  );
  return {
    counts,
    countView,
    measured,
    measureView,
    async checkStatus(signal: AbortSignal) {
      const [loss, retained, needed] = await Promise.all([
        readUint32Buffer(overflow, signal, 1),
        readUint32Buffer(count, signal, 1),
        readUint32Buffer(required, signal, 1)
      ]);
      checkStatusWord(loss, 'GPUGroupStatistics ' + id + ' capacity');
      if (retained[0] !== keyCount || needed[0] !== keyCount)
        throw new Error('GPUGroupStatistics returned an incomplete ' + id + ' grid.');
    }
  };
}

export function requireCompleteCounts(counts: Uint32Array, expected: number) {
  if (counts.reduce((total, count) => total + count, 0) !== expected)
    throw new Error('GPUGroupStatistics did not account for every point.');
}

export function checkFlags(signal: AbortSignal, flags: readonly [Buffer, string][]) {
  return Promise.all(
    flags.map(async ([buffer, label]) =>
      checkStatusWord(await readUint32Buffer(buffer, signal, 1), label)
    )
  );
}

export function finiteOrNull(value: number) {
  return Number.isFinite(value) ? value : null;
}
