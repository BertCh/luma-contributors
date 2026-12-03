// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// A NOAA GFS wind field near Hurricane Helene for the flow-texture runs. Velocities use the
// drawing world's axes; callers choose the row order of the velocity buffer.

import {getHeleneLongitudeScale, sampleHeleneWind} from '../../../../data/wind';
import type {RunInputContext} from '../../../define-run';
import {getRasterCell} from '../../../pick';

export type VectorFieldInputs = {
  columns: number;
  rows: number;
  /** Cell size in world units. */
  cellSize: number;
  /** (u, v) per cell in world units per second. */
  velocities: Float32Array;
  /** Speed per cell in m/s, for a context raster (row 0 at the top). */
  speeds: Float32Array;
  /** Speed per cell in the operation's units (the length of its u, v), same layout as `speeds`. */
  operationSpeeds: Float32Array;
};

/** The index into `speeds` and `operationSpeeds` of the cell under a drawing-world position. */
export function getFieldCellIndex(field: VectorFieldInputs, x: number, y: number): number {
  return getRasterCell(
    field.columns,
    field.rows,
    [0, 0, field.columns * field.cellSize, field.rows * field.cellSize],
    x,
    y
  ).index;
}

export async function createWindField(
  context: RunInputContext,
  rowOrder: 'south-first' | 'north-first' = 'south-first',
  rows = 40
): Promise<VectorFieldInputs> {
  const {world} = context;
  const columns = Math.max(24, Math.round(rows * world.width));
  const cellSize = world.height / rows;
  const {east, north} = await sampleHeleneWind(columns, rows);
  const velocities = new Float32Array(columns * rows * 2);
  const speeds = new Float32Array(columns * rows);
  const operationSpeeds = new Float32Array(columns * rows);
  // Scale wind into drawing coordinates, accounting for the forecast window's longitude spacing.
  for (let row = 0; row < rows; row++) {
    const longitudeScale = getHeleneLongitudeScale(row, rows) * world.width;
    for (let column = 0; column < columns; column++) {
      const source = row * columns + column;
      const destination = rowOrder === 'north-first' ? source : (rows - row - 1) * columns + column;
      const u = (east[source] * longitudeScale) / 100;
      const v = north[source] / 100;
      velocities[2 * destination] = u;
      velocities[2 * destination + 1] = v;
      speeds[source] = Math.hypot(east[source], north[source]);
      operationSpeeds[source] = Math.hypot(u, v);
    }
  }
  return {columns, rows, cellSize, velocities, speeds, operationSpeeds};
}
