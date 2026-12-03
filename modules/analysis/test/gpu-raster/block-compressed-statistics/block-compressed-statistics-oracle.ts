// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {decodeBlockCodecOracle} from '../block-codec/block-codec-oracle';

export type DenseRaster = {
  grid: GPURasterMetadata;
  values: ArrayLike<number>;
  validity: ArrayLike<number>;
  blockErrors: ArrayLike<number>;
};

/** Materialize the independent codec oracle's decoded raster before doing any analysis. */
export function decodeDenseRaster(
  grid: GPURasterMetadata,
  words: readonly number[],
  blockErrors: ArrayLike<number>
): DenseRaster {
  const {values, validity} = decodeBlockCodecOracle(words, grid.width, grid.height);
  return {grid, values, validity, blockErrors};
}

function getCellError(raster: DenseRaster, cell: number): number {
  const {width} = raster.grid;
  const blockColumn = Math.floor((cell % width) / 4);
  const blockRow = Math.floor(cell / width / 4);
  return raster.blockErrors[blockRow * Math.ceil(width / 4) + blockColumn];
}

function summarizeDenseCells(raster: DenseRaster, cells: Iterable<number>) {
  let minimum = Infinity;
  let maximum = -Infinity;
  let sum = 0;
  let validCount = 0;
  let maximumError = 0;
  for (const cell of cells) {
    if (!raster.validity[cell]) continue;
    const value = raster.values[cell];
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
    sum += value;
    maximumError = Math.max(maximumError, getCellError(raster, cell));
    validCount++;
  }
  return validCount
    ? {minimum, maximum, mean: sum / validCount, maximumError, validCount, validity: 1}
    : {minimum: NaN, maximum: NaN, mean: NaN, maximumError: NaN, validCount: 0, validity: 0};
}

export function getDenseZonalStatistics(
  raster: DenseRaster,
  offsets: Uint32Array,
  indices: Uint32Array
) {
  return Array.from(offsets.subarray(0, -1), (begin, zone) => {
    const end = offsets[zone + 1];
    return summarizeDenseCells(
      raster,
      begin <= end && end <= indices.length ? indices.subarray(begin, end) : []
    );
  });
}

export function getDenseFocalStatistics(raster: DenseRaster, radius: number) {
  const {width, height} = raster.grid;
  return Array.from({length: width * height}, (_, center) => {
    const centerColumn = center % width;
    const centerRow = Math.floor(center / width);
    const cells = [];
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        if (Math.max(Math.abs(column - centerColumn), Math.abs(row - centerRow)) <= radius) {
          cells.push(row * width + column);
        }
      }
    }
    return summarizeDenseCells(raster, cells);
  });
}

/** Uses the tensor-product hat function on the fully decoded raster in float64. */
export function getDenseBilinearSamples(raster: DenseRaster, positions: Float32Array) {
  const {grid} = raster;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const centerShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const invalid = {values: NaN, maximumError: NaN, validity: 0};
  return Array.from({length: positions.length / 2}, (_, query) => {
    const horizontal = positions[query * 2] - originX;
    const vertical = positions[query * 2 + 1] - originY;
    const centerColumn = (rowY * horizontal - rowX * vertical) / determinant - centerShift;
    const centerRow = (columnX * vertical - columnY * horizontal) / determinant - centerShift;
    if (
      !Number.isFinite(centerColumn) ||
      !Number.isFinite(centerRow) ||
      centerColumn < -0.5 ||
      centerColumn > grid.width - 0.5 ||
      centerRow < -0.5 ||
      centerRow > grid.height - 0.5
    ) {
      return invalid;
    }
    const pixelColumn = Math.min(grid.width - 1, Math.max(0, centerColumn));
    const pixelRow = Math.min(grid.height - 1, Math.max(0, centerRow));
    let values = 0;
    let maximumError = 0;
    for (let row = 0; row < grid.height; row++) {
      for (let column = 0; column < grid.width; column++) {
        const weight = (1 - Math.abs(pixelColumn - column)) * (1 - Math.abs(pixelRow - row));
        if (Math.abs(pixelColumn - column) >= 1 || Math.abs(pixelRow - row) >= 1) continue;
        const cell = row * grid.width + column;
        if (!raster.validity[cell]) return invalid;
        values += weight * raster.values[cell];
        maximumError = Math.max(maximumError, getCellError(raster, cell));
      }
    }
    return {values, maximumError, validity: 1};
  });
}

export function getWorldPositions(grid: GPURasterMetadata, coordinates: readonly number[][]) {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  return Float32Array.from(
    coordinates.flatMap(([column, row]) => [
      originX + columnX * (column + shift) + rowX * (row + shift),
      originY + columnY * (column + shift) + rowY * (row + shift)
    ])
  );
}
