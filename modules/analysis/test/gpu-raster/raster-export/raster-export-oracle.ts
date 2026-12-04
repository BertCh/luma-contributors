// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import fixture from './raster-export-fixtures.json';

export const RASTER_EXPORT_FIXTURE = fixture;
export const RASTER_EXPORT_GRID = {
  width: fixture.width,
  height: fixture.height,
  affine: [2, 0.5, 100, 0.25, -3, 200],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'EPSG:3857'}
} as const satisfies GPURasterMetadata;

export function referenceRasterPyramid(
  grid: GPURasterMetadata,
  values: readonly (number | null)[],
  policy: 'average' | 'mode' | 'nearest',
  maximumLevels: number
) {
  const result = [{width: grid.width, height: grid.height, values: [...values]}];
  for (let level = 1; level <= maximumLevels; level++) {
    const previous = result[level - 1];
    if (previous.width === 1 && previous.height === 1) break;
    const width = Math.ceil(previous.width / 2);
    const height = Math.ceil(previous.height / 2);
    const factor = 2 ** level;
    const overview = Array.from({length: width * height}, (_, index) => {
      const column = index % width;
      const row = Math.floor(index / width);
      // Continuous pixels compare against the original samples directly, in binary64.
      // Categorical modes and nearest use the previous level.
      const source = policy === 'average' ? result[0] : previous;
      const stride = policy === 'average' ? factor : 2;
      const left = column * stride;
      const top = row * stride;
      const right = Math.min(left + stride, source.width);
      const bottom = Math.min(top + stride, source.height);
      if (policy === 'nearest') {
        const centerColumn = Math.floor((left + right - 1) / 2);
        const centerRow = Math.floor((top + bottom - 1) / 2);
        return source.values[centerRow * source.width + centerColumn];
      }
      const contributors = source.values.filter((value, sourceIndex) => {
        const sourceColumn = sourceIndex % source.width;
        const sourceRow = Math.floor(sourceIndex / source.width);
        return (
          value !== null &&
          sourceColumn >= left &&
          sourceColumn < right &&
          sourceRow >= top &&
          sourceRow < bottom
        );
      }) as number[];
      if (contributors.length === 0) return null;
      if (policy === 'average') {
        return contributors.reduce((sum, value) => sum + value, 0) / contributors.length;
      }
      const counts = new Map<number, number>();
      for (const value of contributors) counts.set(value, (counts.get(value) ?? 0) + 1);
      return [...counts].sort(
        ([first, firstCount], [second, secondCount]) => secondCount - firstCount || first - second
      )[0][0];
    });
    result.push({width, height, values: overview});
  }
  return result;
}

export function referenceContinuousBase(): (number | null)[] {
  const {input, validity, noDataValue, scale, offset} = fixture.continuous;
  return input.map((value, index) =>
    validity[index] && value !== null && value !== noDataValue ? value * scale + offset : null
  );
}

export function referenceCategoricalBase(): (number | null)[] {
  const {input, validity, noDataValue} = fixture.categorical;
  return input.map((value, index) => (validity[index] && value !== noDataValue ? value : null));
}

export function referenceTileAffine(
  grid: GPURasterMetadata,
  level: number,
  left: number,
  top: number
): GPURasterMetadata['affine'] {
  const horizontalFactor = 2 ** Math.min(level, Math.ceil(Math.log2(grid.width)));
  const verticalFactor = 2 ** Math.min(level, Math.ceil(Math.log2(grid.height)));
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const column =
    left * horizontalFactor +
    (grid.pixelInterpretation === 'point' ? (horizontalFactor - 1) / 2 : 0);
  const row =
    top * verticalFactor + (grid.pixelInterpretation === 'point' ? (verticalFactor - 1) / 2 : 0);
  return [
    columnX * horizontalFactor,
    rowX * verticalFactor,
    originX + columnX * column + rowX * row,
    columnY * horizontalFactor,
    rowY * verticalFactor,
    originY + columnY * column + rowY * row
  ];
}
