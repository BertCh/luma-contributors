// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_RASTER_D8_DIRECTIONS} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {TerrainDepressionQueue} from './terrain-depression-queue';

/** Pixel coordinates in the full raster. Page arrays use the clipped width as row stride. */
export type TerrainDepressionTile = Readonly<{
  column: number;
  row: number;
  width: number;
  height: number;
}>;

export type TerrainDepressionTileInput = {
  /** Row-major calibrated elevations. Nonfinite samples are invalid. */
  elevation: Float32Array;
  /** Optional row-major mask. Zero invalidates the matching sample. */
  validity?: Uint32Array;
};

export type TerrainDepressionTileOutput = {
  filledElevation: Float32Array;
  validity: Uint32Array;
};

export const INVALID_SPILL_KEY = 0xffffffff;
export const OUTLET_SPILL_KEY = 0;

export type LocalDepressionFill = {
  /** Ordered float32 keys. Invalid cells have key and label 0xffffffff. */
  keys: Uint32Array;
  /** Zero is a real outlet. Each artificial outlet uses its one-based perimeter position. */
  labels: Uint32Array;
  invalidCount: number;
};

function getElevationKey(word: number): number {
  // Same order as the resident spill fill, including -0 before +0 and exact subnormals.
  return word >= 0x80000000 ? ~word >>> 0 : (word | 0x80000000) >>> 0;
}

export function getElevationWord(key: number): number {
  return key >= 0x80000000 ? key & 0x7fffffff : ~key >>> 0;
}

export function isDepressionTilePerimeter(
  column: number,
  row: number,
  width: number,
  height: number
): boolean {
  return column === 0 || row === 0 || column === width - 1 || row === height - 1;
}

export function getDepressionTilePerimeterCount(width: number, height: number): number {
  return width * height - Math.max(width - 2, 0) * Math.max(height - 2, 0);
}

/** Multi-source Priority-Flood. Cells are marked on discovery because entering a cell always
 * costs its own elevation and the queue expands the least bottleneck found so far. */
export function fillDepressionTile(
  grid: GPURasterMetadata,
  tile: TerrainDepressionTile,
  input: TerrainDepressionTileInput
): LocalDepressionFill {
  const {width, height} = tile;
  const {elevation, validity} = input;
  const cellCount = width * height;
  const words = new Uint32Array(elevation.buffer, elevation.byteOffset, cellCount);
  const source = new Uint32Array(cellCount);
  const keys = new Uint32Array(cellCount).fill(INVALID_SPILL_KEY);
  const labels = new Uint32Array(cellCount).fill(INVALID_SPILL_KEY);
  const queue = new TerrainDepressionQueue(keys);

  let invalidCount = 0;
  for (let cell = 0; cell < cellCount; cell++) {
    if (validity?.[cell] === 0 || (words[cell] & 0x7fffffff) >= 0x7f800000) {
      invalidCount++;
      source[cell] = INVALID_SPILL_KEY;
    } else {
      source[cell] = getElevationKey(words[cell]);
    }
  }

  let perimeterPosition = 0;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      const perimeter = isDepressionTilePerimeter(column, row, width, height);
      if (perimeter) perimeterPosition++;
      if (source[cell] === INVALID_SPILL_KEY) continue;
      const globalColumn = tile.column + column;
      const globalRow = tile.row + row;
      const outlet =
        isDepressionTilePerimeter(globalColumn, globalRow, grid.width, grid.height) ||
        GPU_RASTER_D8_DIRECTIONS.some(({columnOffset, rowOffset}) => {
          const neighborColumn = column + columnOffset;
          const neighborRow = row + rowOffset;
          return (
            neighborColumn >= 0 &&
            neighborColumn < width &&
            neighborRow >= 0 &&
            neighborRow < height &&
            source[neighborRow * width + neighborColumn] === INVALID_SPILL_KEY
          );
        });
      if (!perimeter && !outlet) continue;
      keys[cell] = source[cell];
      labels[cell] = outlet ? 0 : perimeterPosition;
      queue.pushOrDecrease(cell);
    }
  }

  while (!queue.empty) {
    const cell = queue.pop();
    const column = cell % width;
    const row = Math.floor(cell / width);
    for (const {columnOffset, rowOffset} of GPU_RASTER_D8_DIRECTIONS) {
      const neighborColumn = column + columnOffset;
      const neighborRow = row + rowOffset;
      if (neighborColumn < 0 || neighborColumn >= width || neighborRow < 0 || neighborRow >= height)
        continue;
      const neighbor = neighborRow * width + neighborColumn;
      if (source[neighbor] === INVALID_SPILL_KEY || labels[neighbor] !== INVALID_SPILL_KEY)
        continue;
      keys[neighbor] = Math.max(source[neighbor], keys[cell]);
      labels[neighbor] = labels[cell];
      queue.pushOrDecrease(neighbor);
    }
  }
  return {keys, labels, invalidCount};
}

export function finishDepressionTileOnCPU(
  local: LocalDepressionFill,
  spillLevels: Uint32Array
): TerrainDepressionTileOutput {
  const words = new Uint32Array(local.keys.length);
  const validity = new Uint32Array(local.keys.length);
  for (let cell = 0; cell < words.length; cell++) {
    const label = local.labels[cell];
    const key =
      label === INVALID_SPILL_KEY
        ? INVALID_SPILL_KEY
        : Math.max(local.keys[cell], spillLevels[label]);
    const valid = key !== INVALID_SPILL_KEY;
    words[cell] = valid ? getElevationWord(key) : 0x7fc00000;
    validity[cell] = Number(valid);
  }
  return {filledElevation: new Float32Array(words.buffer), validity};
}
