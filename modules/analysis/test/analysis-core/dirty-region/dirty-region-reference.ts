// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';

const TILE_SIZE = 8;

/** Small-grid oracle. Enumerate dirty cells and test neighborhoods directly. */
export function referenceDirtyRegion(
  width: number,
  height: number,
  radii: readonly number[],
  seed: GPURasterPixelBounds,
  firstStage = 0
) {
  const [left, top, right, bottom] = seed;
  const complete = Number(
    firstStage >= 0 && firstStage < radii.length && left <= right && top <= bottom
  );
  const tileColumns = Math.ceil(width / TILE_SIZE);
  const tileRows = Math.ceil(height / TILE_SIZE);
  const cells = Array.from({length: width * height}, (_, index) => ({
    column: index % width,
    row: Math.floor(index / width)
  }));
  const edited = complete
    ? cells.filter(
        ({column, row}) => column >= left && column < right && row >= top && row < bottom
      )
    : [];
  let dirty: typeof cells = [];
  const stages = radii.map((radius, stageIndex) => {
    const inputs = stageIndex === firstStage ? edited : dirty;
    dirty = cells.filter(({column, row}) =>
      inputs.some(
        input => Math.max(Math.abs(column - input.column), Math.abs(row - input.row)) <= radius
      )
    );
    const tileMask = Array<number>(tileColumns * tileRows).fill(0);
    for (const {column, row} of dirty) {
      tileMask[Math.floor(row / TILE_SIZE) * tileColumns + Math.floor(column / TILE_SIZE)] = 1;
    }
    const pixelBounds =
      dirty.length === 0
        ? [0, 0, 0, 0]
        : [
            Math.min(...dirty.map(({column}) => column)),
            Math.min(...dirty.map(({row}) => row)),
            Math.max(...dirty.map(({column}) => column)) + 1,
            Math.max(...dirty.map(({row}) => row)) + 1
          ];
    const visited = cells.map(
      ({column, row}) =>
        tileMask[Math.floor(row / TILE_SIZE) * tileColumns + Math.floor(column / TILE_SIZE)]
    );
    return {pixelBounds, tileMask, count: tileMask.reduce((sum, flag) => sum + flag, 0), visited};
  });
  return {stages, complete, invalidCount: 1 - complete};
}

/** Brute-force full raster, on the unit pixel grid with clamped edges and finite test inputs. */
export function referenceRasterChain(
  width: number,
  height: number,
  values: Float32Array,
  threshold: number
) {
  function valueAt(raster: Float32Array, column: number, row: number): number {
    const clampedColumn = Math.max(0, Math.min(width - 1, column));
    const clampedRow = Math.max(0, Math.min(height - 1, row));
    return raster[clampedRow * width + clampedColumn];
  }

  const mean = Float32Array.from(values, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    let sum = 0;
    for (const offsetRow of [-1, 0, 1]) {
      for (const offsetColumn of [-1, 0, 1]) {
        sum += valueAt(values, column + offsetColumn, row + offsetRow);
      }
    }
    return sum / 9;
  });
  const slope = Float32Array.from(values, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    let columnDifference = 0;
    let rowDifference = 0;
    for (const offset of [-1, 0, 1]) {
      const weight = offset === 0 ? 2 : 1;
      columnDifference +=
        weight *
        (valueAt(mean, column + 1, row + offset) - valueAt(mean, column - 1, row + offset));
      rowDifference +=
        weight *
        (valueAt(mean, column + offset, row + 1) - valueAt(mean, column + offset, row - 1));
    }
    return Math.hypot(columnDifference, rowDifference) / 8;
  });
  return {mean, slope, selection: Uint32Array.from(slope, value => Number(value > threshold))};
}
