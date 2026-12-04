// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateMaximumCount, validateRequirement} from '../kernels/gpu-contributor-utils';

/** Maximum cell count addressable by a uint32 linear index. @internal */
export const RASTER_GRID_MAXIMUM_CELL_COUNT = 4294967295;

/** Captures declared grid fields and CRS JSON without retaining caller metadata. @internal */
export function snapshotRasterGrid(grid: GPURasterMetadata): Readonly<
  Omit<GPURasterMetadata, 'coordinateReferenceSystem'> & {
    coordinateReferenceSystem?: Readonly<
      NonNullable<GPURasterMetadata['coordinateReferenceSystem']>
    >;
  }
> {
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  return Object.freeze({
    ...captured,
    affine: Object.freeze([...captured.affine]) as typeof grid.affine,
    levelZeroOrigin: captured.levelZeroOrigin
      ? (Object.freeze([...captured.levelZeroOrigin]) as typeof grid.levelZeroOrigin)
      : undefined,
    coordinateReferenceSystem: captured.coordinateReferenceSystem
      ? Object.freeze(
          JSON.parse(
            JSON.stringify(
              captureConstructionFields(captured.coordinateReferenceSystem, [
                'authority',
                'wellKnownText',
                'projectionJson'
              ])
            )
          ) as NonNullable<typeof grid.coordinateReferenceSystem>
        )
      : undefined
  });
}

/**
 * Throws unless the grid width and height are positive integers whose product fits in uint32 and
 * the affine is finite.
 *
 * @returns The pixel count.
 * @internal
 */
export function validateRasterGrid(id: string, grid: GPURasterMetadata): number {
  const {width, height, affine} = grid;
  validateRequirement(
    id,
    Number.isSafeInteger(width) && Number.isSafeInteger(height) && width >= 1 && height >= 1,
    'grid dimensions must be positive integers'
  );
  const cellCount = width * height;
  validateMaximumCount(
    id,
    `grid cell count (${cellCount})`,
    cellCount,
    RASTER_GRID_MAXIMUM_CELL_COUNT
  );
  if (affine.length !== 6 || !affine.every(Number.isFinite)) {
    throw new Error(`${id} grid affine must be six finite values`);
  }
  return width * height;
}

/** Translates a captured grid by half-open pixel bounds. @internal */
export function translateRasterGridWindow(
  grid: Readonly<GPURasterMetadata>,
  [left, top, right, bottom]: GPURasterPixelBounds
): Readonly<GPURasterMetadata> {
  // Overview metadata does not specify the ratio to level zero.
  let levelZeroOrigin = grid.levelZeroOrigin;
  if ((grid.level ?? 0) === 0) {
    const [baseColumn, baseRow] = levelZeroOrigin ?? [0, 0];
    levelZeroOrigin = Object.freeze([baseColumn + left, baseRow + top] as const);
  } else if (left !== 0 || top !== 0) {
    levelZeroOrigin = undefined;
  }
  return Object.freeze({
    ...grid,
    width: right - left,
    height: bottom - top,
    affine: Object.freeze(translateRasterGridAffine(grid.affine, left, top)),
    levelZeroOrigin
  });
}

/** Translates a pixel-to-world affine to a new pixel origin. @internal */
export function translateRasterGridAffine(
  affine: GPURasterMetadata['affine'],
  column: number,
  row: number
): GPURasterMetadata['affine'] {
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  return [
    columnX,
    rowX,
    originX + columnX * column + rowX * row,
    columnY,
    rowY,
    originY + columnY * column + rowY * row
  ];
}
