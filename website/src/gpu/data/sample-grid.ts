// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Round an encoded sample as NumPy does, using even integers for exact ties. */
export function roundToEven(value: number): number {
  const lower = Math.floor(value);
  return value - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(value);
}

function interpolate(first: number, second: number, fraction: number): number {
  return fraction === 0 ? first : first * (1 - fraction) + second * fraction;
}

/** Resample north-up values. A centered crop preserves square cells by default. */
export function sampleGrid(
  source: ArrayLike<number>,
  sourceWidth: number,
  sourceHeight: number,
  columns: number,
  rows: number,
  offset = 0,
  preserveExtent = false
): Float32Array {
  const step = Math.min(sourceWidth / columns, sourceHeight / rows);
  const columnStep = preserveExtent ? sourceWidth / columns : step;
  const rowStep = preserveExtent ? sourceHeight / rows : step;
  const left = (sourceWidth - columnStep * columns) / 2;
  const top = (sourceHeight - rowStep * rows) / 2;
  const values = new Float32Array(columns * rows);
  for (let row = 0; row < rows; row++) {
    const y = Math.max(0, top + (row + 0.5) * rowStep - 0.5);
    const y0 = Math.floor(y);
    const y1 = Math.min(sourceHeight - 1, y0 + 1);
    for (let column = 0; column < columns; column++) {
      const x = Math.max(0, left + (column + 0.5) * columnStep - 0.5);
      const x0 = Math.floor(x);
      const x1 = Math.min(sourceWidth - 1, x0 + 1);
      const north = interpolate(
        source[offset + y0 * sourceWidth + x0],
        source[offset + y0 * sourceWidth + x1],
        x - x0
      );
      const south = interpolate(
        source[offset + y1 * sourceWidth + x0],
        source[offset + y1 * sourceWidth + x1],
        x - x0
      );
      values[row * columns + column] = interpolate(north, south, y - y0);
    }
  }
  return values;
}

/** Area average the centered crop of a measured terrain grid to avoid aliasing narrow ridges. */
export function averageTerrainGrid(
  source: Float32Array,
  sourceWidth: number,
  sourceHeight: number,
  columns: number,
  rows: number
): Float32Array {
  const step = Math.min(sourceWidth / columns, sourceHeight / rows);
  if (step <= 1) return sampleGrid(source, sourceWidth, sourceHeight, columns, rows);
  const left = Math.max(0, (sourceWidth - step * columns) / 2);
  const top = Math.max(0, (sourceHeight - step * rows) / 2);
  const values = new Float32Array(columns * rows);
  for (let row = 0; row < rows; row++) {
    const north = top + row * step;
    const south = Math.min(sourceHeight, north + step);
    for (let column = 0; column < columns; column++) {
      const west = left + column * step;
      const east = Math.min(sourceWidth, west + step);
      let total = 0;
      for (let sourceRow = Math.floor(north); sourceRow < south; sourceRow++) {
        const height = Math.min(sourceRow + 1, south) - Math.max(sourceRow, north);
        for (let sourceColumn = Math.floor(west); sourceColumn < east; sourceColumn++) {
          const width = Math.min(sourceColumn + 1, east) - Math.max(sourceColumn, west);
          total += source[sourceRow * sourceWidth + sourceColumn] * width * height;
        }
      }
      values[row * columns + column] = total / ((east - west) * (south - north));
    }
  }
  return values;
}
