// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/** Binary64 reference, with independently evaluated base-ten conversion. */
export function convertBackscatter(
  values: ArrayLike<number>,
  encoding: 'intensity' | 'decibels',
  validity?: ArrayLike<number>,
  noDataValue?: number
): number[] {
  const storedNoData = noDataValue === undefined ? undefined : Math.fround(noDataValue);
  return Array.from(values, (value, pixel) => {
    if (validity?.[pixel] === 0 || value === storedNoData || !Number.isFinite(value)) return NaN;
    const power = encoding === 'decibels' ? 10 ** (value / 10) : value;
    return power >= 0 && power <= MAXIMUM_FLOAT32 ? power : NaN;
  });
}

/** Materializes each window, then computes a binary64 mean and a separate centered variance. */
export function applyLeeFilter(
  values: readonly number[],
  width: number,
  height: number,
  radius: number,
  noiseVariance: number,
  borderMode: 'nodata' | 'clamp' = 'nodata'
): number[] {
  if (!Number.isFinite(noiseVariance) || noiseVariance < 0) return values.map(() => NaN);
  return values.map((center, pixel) => {
    if (!Number.isFinite(center) || center < 0) return NaN;
    if (noiseVariance === 0) return center;
    const centerColumn = pixel % width;
    const centerRow = Math.floor(pixel / width);
    const window: number[] = [];
    for (let row = centerRow - radius; row <= centerRow + radius; row++) {
      for (let column = centerColumn - radius; column <= centerColumn + radius; column++) {
        const inside = row >= 0 && row < height && column >= 0 && column < width;
        if (!inside && borderMode === 'nodata') continue;
        const sourceRow = Math.max(0, Math.min(row, height - 1));
        const sourceColumn = Math.max(0, Math.min(column, width - 1));
        const power = values[sourceRow * width + sourceColumn];
        if (Number.isFinite(power) && power >= 0) window.push(power);
      }
    }
    if (window.length < 2) return center;
    const mean = window.reduce((sum, power) => sum + power, 0) / window.length;
    const variance =
      window.reduce((sum, power) => sum + (power - mean) ** 2, 0) / (window.length - 1);
    const weight = variance === 0 ? 0 : Math.max(0, 1 - (noiseVariance * mean ** 2) / variance);
    return mean + weight * (center - mean);
  });
}
