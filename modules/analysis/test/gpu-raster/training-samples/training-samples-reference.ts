// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterTrainingSamplesParameters} from '../../../src/raster-analysis/training-samples/index';
import {getReferenceSample} from '../../analysis-core/counter-random-stream/counter-random-stream-oracle';

export const MISSING = 0xffffffff;
export const TRAINING_GRID: GPURasterMetadata = {
  width: 14,
  height: 7,
  affine: [2, 0, 100, 0, -3, 200],
  pixelInterpretation: 'area'
};
export const CLASS_COUNT = 3;
export const FOLD_COUNT = 2;
export const TRAINING_PARAMETERS = {seed: 29, scenario: 11, samplesPerClass: 2};

export const cell = (column: number, row: number): number => row * TRAINING_GRID.width + column;

export function makeTrainingRaster() {
  const {width, height} = TRAINING_GRID;
  const length = width * height;
  const labels = new Uint32Array(length).fill(MISSING);
  const labelValidity = new Uint32Array(length).fill(1);
  const blocks = Uint32Array.from({length}, (_, index) => {
    const column = index % width;
    return column < 5 ? 0 : column < 10 ? 1 : 2;
  });
  const features = [
    Float32Array.from({length}, (_, index) => index + 0.25),
    Float32Array.from({length}, (_, index) => 1000 - 2 * index)
  ];
  const featureValidity = new Uint32Array(length).fill(3);
  for (const [column, row] of [
    [1, 1],
    [2, 1],
    [3, 1],
    [1, 4],
    [2, 4],
    [0, 3],
    [4, 3],
    [5, 3],
    [6, 1],
    [7, 1],
    [8, 1],
    [6, 4]
  ]) {
    labels[cell(column, row)] = 0;
  }
  for (const [column, row] of [
    [2, 2],
    [3, 2],
    [1, 2],
    [8, 4],
    [8, 5],
    [6, 5],
    [9, 2],
    [10, 2],
    [11, 1],
    [12, 1],
    [11, 4],
    [12, 4],
    [12, 5],
    [0, 6],
    [13, 0]
  ]) {
    labels[cell(column, row)] = 1;
  }
  labels[cell(12, 2)] = 7;
  labels[cell(0, 0)] = 2;
  labelValidity[cell(1, 2)] = 0;
  featureValidity[cell(6, 6)] = 0;
  features[0][cell(13, 6)] = NaN;
  features[1][cell(9, 5)] = Infinity;
  blocks[cell(0, 6)] = 34;
  blocks[cell(13, 0)] = MISSING;

  return {labels, labelValidity, blocks, features, featureValidity};
}

/** Explicit Cartesian product, used to inspect every feature cell and check fold isolation. */
export function getFootprint(source: number, radius: number): number[] | undefined {
  const middleRow = Math.floor(source / TRAINING_GRID.width);
  const middleColumn = source % TRAINING_GRID.width;
  const cells: number[] = [];
  for (let row = middleRow - radius; row <= middleRow + radius; row++) {
    for (let column = middleColumn - radius; column <= middleColumn + radius; column++) {
      if (row < 0 || row >= TRAINING_GRID.height || column < 0 || column >= TRAINING_GRID.width) {
        return undefined;
      }
      cells.push(cell(column, row));
    }
  }
  return cells;
}

/** Exhaustively enumerate the fixture for each class and fold, then sort each group directly. */
export function enumerateTrainingSamples(
  raster: ReturnType<typeof makeTrainingRaster>,
  blockFolds: Uint32Array,
  radius: number,
  parameters: GPURasterTrainingSamplesParameters,
  capacity: number
) {
  const classCounts: number[] = [];
  const eligible: number[][] = [];
  const selected: {
    source: number;
    label: number;
    block: number;
    fold: number;
    features: number[];
  }[] = [];
  for (let fold = 0; fold < FOLD_COUNT; fold++) {
    for (let label = 0; label < CLASS_COUNT; label++) {
      const candidates = [];
      for (const [source, value] of raster.labels.entries()) {
        const block = raster.blocks[source];
        if (value !== label || !raster.labelValidity[source] || blockFolds[block] !== fold) {
          continue;
        }
        const footprint = getFootprint(source, radius);
        if (
          !footprint ||
          !footprint.every(
            pixel =>
              raster.blocks[pixel] === block &&
              raster.featureValidity[pixel] !== 0 &&
              raster.features.every(band => Number.isFinite(band[pixel]))
          )
        ) {
          continue;
        }
        const {uint32: priority} = getReferenceSample({
          seed: parameters.seed,
          scenario: parameters.scenario,
          cell: source,
          step: 0,
          draw: 0
        });
        candidates.push({source, label, block, fold, footprint, priority});
      }
      classCounts.push(candidates.length);
      eligible.push(candidates.map(candidate => candidate.source));
      candidates.sort(
        (left, right) => left.priority - right.priority || left.source - right.source
      );
      for (const {source, block, footprint} of candidates.slice(0, parameters.samplesPerClass)) {
        selected.push({
          source,
          label,
          block,
          fold,
          features: footprint.flatMap(pixel => raster.features.map(band => band[pixel]))
        });
      }
    }
  }

  const count = Math.min(capacity, selected.length);
  return {
    classCounts,
    eligible,
    rows: selected.slice(0, capacity),
    status: {
      count,
      requiredCount: selected.length,
      overflow: Number(selected.length > capacity),
      complete: Number(selected.length <= capacity)
    }
  };
}
