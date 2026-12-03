// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The contour operations and the context raster share the native north-first elevation rows.

import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import type {RunInputContext} from '../../../define-run';
import {getRasterCell} from '../../../pick';
import {sampleElevation, normalizeElevation} from '../../../../data/elevation';

type RasterGrid = ReturnType<typeof makeGPURasterMetadata>;

export const LEVEL_CAPACITY = 8;
/** Values span 0 to this, so levels are readable numbers. */
export const FIELD_MAXIMUM = 100;

export type IsoInputs = {
  columns: number;
  rows: number;
  cellCount: number;
  grid: RasterGrid;
  /** World extent `[minX, minY, maxX, maxY]` used for picking. */
  extent: readonly [number, number, number, number];
  values: Float32Array;
};

export async function createIsoInputs(context: RunInputContext, rows = 40): Promise<IsoInputs> {
  const {world} = context;
  const columns = Math.max(24, Math.round(rows * world.width));
  context.reportInputNote?.(
    `Contour geometry uses a ${columns} × ${rows} grid for interactive updates.`
  );
  const elevation = normalizeElevation((await sampleElevation(columns, rows)).elevation);
  const cellCount = columns * rows;
  const values = elevation.map(value => FIELD_MAXIMUM * value);
  return {
    columns,
    rows,
    cellCount,
    grid: makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    }),
    extent: [0, 0, world.width, world.height],
    values
  };
}

/** Evenly spaced levels or breaks: `first + index * interval`, padded to the buffer capacity. */
export function getLevels(first: number, interval: number): Float32Array {
  return Float32Array.from({length: LEVEL_CAPACITY}, (_, index) => first + index * interval);
}

/** The field value under a drawing-world position (nearest cell). */
export function sampleValue(inputs: IsoInputs, x: number, y: number): number {
  const cell = getRasterCell(inputs.columns, inputs.rows, inputs.extent, x, y);
  return inputs.values[cell.index];
}

/** Levels that contain `anchor` first, then alternate above and below it: anchor, +1, -1, +2, ... */
export function getLevelsAround(anchor: number, interval: number): Float32Array {
  return Float32Array.from({length: LEVEL_CAPACITY}, (_, index) => {
    const step = Math.ceil(index / 2);
    return anchor + (index % 2 === 1 ? step : -step) * interval;
  });
}

/** Ascending breaks of which the middle one equals `value`, so a band boundary crosses it. */
export function getBreaksThrough(
  value: number,
  interval: number,
  breakCount: number
): Float32Array {
  const below = Math.floor(breakCount / 2);
  return getLevels(value - below * interval, interval);
}
