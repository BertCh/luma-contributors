// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeRasterOverviewMetadata, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterRectilinearGrid} from '../remote-sensing/gpu-raster-conservative-remapping';
import {validateRasterGrid} from '../raster-band-utils';

/** Each resampled band contributes its own dispatches and graph scratch. */
export const MAXIMUM_STACK_ALIGNMENT_BAND_COUNT = 128;
/** Pixel indexing and sample centers use float32 in the reprojection route. */
const MAXIMUM_STACK_ALIGNMENT_AXIS = 2 ** 24;
/** Published overview limit, including mode's quadratic comparisons per footprint. */
const MAXIMUM_OVERVIEW_SCALE = 8;
/** Pixel-space tolerance for recognizing a shared affine lattice after binary64 arithmetic. */
const OVERVIEW_ORIGIN_TOLERANCE = 1e-9;
/** Permits roundoff when decimal cell sizes are multiplied into an overview basis. */
const OVERVIEW_LINEAR_TOLERANCE = 8 * Number.EPSILON;
/** Width or height whose last zero-based center plus 0.5 is still exact in float32. */
const MAXIMUM_PROJECTED_AREA_AXIS = 2 ** 23;

export type RasterStackPixelBounds = readonly [number, number, number, number];

export type RasterStackOverviewPlan = {
  scale: readonly [number, number];
  metadata: GPURasterMetadata;
  columnOffset: number;
  rowOffset: number;
};

export function validateStackGrid(id: string, name: string, grid: GPURasterMetadata): number {
  validateRequirement(
    id,
    Array.isArray(grid?.affine),
    `${name}.affine must contain six finite values`
  );
  validateRequirement(
    id,
    grid.level === undefined || (Number.isSafeInteger(grid.level) && grid.level >= 0),
    `${name}.level must be a non-negative integer`
  );
  validateRequirement(
    id,
    grid.levelZeroOrigin === undefined ||
      (Array.isArray(grid.levelZeroOrigin) &&
        grid.levelZeroOrigin.length === 2 &&
        grid.levelZeroOrigin.every(Number.isFinite)),
    `${name}.levelZeroOrigin must contain two finite coordinates`
  );
  const cellCount = validateRasterGrid(`${id} ${name}`, grid);
  validateCapacity(id, `${name}.width`, grid.width, 1, MAXIMUM_STACK_ALIGNMENT_AXIS);
  validateCapacity(id, `${name}.height`, grid.height, 1, MAXIMUM_STACK_ALIGNMENT_AXIS);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    `${name}.pixelInterpretation must be area or point`
  );
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    `${name}.affine must have a finite nonzero determinant`
  );
  return cellCount;
}

function validateStackPixelBounds(
  id: string,
  bounds: RasterStackPixelBounds,
  grid: GPURasterMetadata
): void {
  const [left, top, right, bottom] = bounds;
  validateRequirement(
    id,
    bounds.length === 4 &&
      bounds.every(Number.isSafeInteger) &&
      left >= 0 &&
      top >= 0 &&
      left < right &&
      top < bottom &&
      right <= grid.width &&
      bottom <= grid.height,
    'pixelBounds must be a nonempty integer [left, top, right, bottom] window inside destinationGrid'
  );
}

/** Pack a new [left, top, right, bottom) window for the recipe's uint32 pixelBounds view. */
export function getGPURasterStackAlignmentPixelBounds(
  grid: GPURasterMetadata,
  bounds: RasterStackPixelBounds
): Uint32Array {
  const id = 'raster-stack-alignment';
  validateStackGrid(id, 'destinationGrid', grid);
  validateRequirement(id, Array.isArray(bounds), 'pixelBounds must contain four integer edges');
  validateStackPixelBounds(id, bounds, grid);
  return Uint32Array.from(bounds);
}

/** Reject a projected affine unless rounding the input positions stays below half a pixel. */
export function validateStackProjectionInput(id: string, grid: GPURasterMetadata): void {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  if (grid.pixelInterpretation === 'area') {
    validateCapacity(
      id,
      'destinationGrid.width for projected area centers',
      grid.width,
      1,
      MAXIMUM_PROJECTED_AREA_AXIS
    );
    validateCapacity(
      id,
      'destinationGrid.height for projected area centers',
      grid.height,
      1,
      MAXIMUM_PROJECTED_AREA_AXIS
    );
  }
  const centerShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const lastColumn = grid.width - 1 + centerShift;
  const lastRow = grid.height - 1 + centerShift;
  const determinant = Math.abs(columnX * rowY - rowX * columnY);
  const errorX = getProjectedAxisError(columnX, rowX, originX, lastColumn, lastRow);
  const errorY = getProjectedAxisError(columnY, rowY, originY, lastColumn, lastRow);
  const columnError = (Math.abs(rowY) * errorX + Math.abs(rowX) * errorY) / determinant;
  const rowError = (Math.abs(columnY) * errorX + Math.abs(columnX) * errorY) / determinant;
  validateRequirement(
    id,
    columnError < 0.5 && rowError < 0.5,
    'destinationGrid.affine must preserve projected centers within half a pixel in float32; supply a local destination frame and matching inverseProjection'
  );
}

function getProjectedAxisError(
  columnStep: number,
  rowStep: number,
  origin: number,
  lastColumn: number,
  lastRow: number
): number {
  const packedColumn = Math.fround(columnStep);
  const packedRow = Math.fround(rowStep);
  const packedOrigin = Math.fround(origin);
  const columnMagnitude = Math.abs(packedColumn) * lastColumn;
  const rowMagnitude = Math.abs(packedRow) * lastRow;
  const columnRoundoff = getFloat32Roundoff(columnMagnitude);
  const rowRoundoff = getFloat32Roundoff(rowMagnitude);
  const productBound = columnMagnitude + rowMagnitude + columnRoundoff + rowRoundoff;
  const sumRoundoff =
    columnMagnitude !== 0 && rowMagnitude !== 0 ? getFloat32Roundoff(productBound) : 0;
  const originAdditionRoundoff =
    packedOrigin === 0 || productBound === 0
      ? 0
      : getFloat32Roundoff(productBound + sumRoundoff + Math.abs(packedOrigin));
  // Casting each coefficient also changes the location. Convert the component bounds back
  // through the inverse destination basis to account for rotation, shear and anisotropy.
  return (
    Math.abs(packedColumn - columnStep) * lastColumn +
    Math.abs(packedRow - rowStep) * lastRow +
    Math.abs(packedOrigin - origin) +
    columnRoundoff +
    rowRoundoff +
    sumRoundoff +
    originAdditionRoundoff
  );
}

function getFloat32Roundoff(magnitude: number): number {
  if (magnitude === 0) return 0;
  if (!Number.isFinite(Math.fround(magnitude))) return Infinity;
  // WebGPU backends may flush subnormal intermediates to zero.
  return 2 ** Math.max(-126, Math.floor(Math.log2(magnitude)) - 24);
}

/** Infer a bounded integer overview only when both basis vectors and center/edge origin agree. */
export function getStackOverviewPlan(
  source: GPURasterMetadata,
  destination: GPURasterMetadata
): RasterStackOverviewPlan | undefined {
  if (source.pixelInterpretation !== destination.pixelInterpretation) return undefined;
  const [sourceColumnX, sourceRowX, , sourceColumnY, sourceRowY] = source.affine;
  const [columnX, rowX, originX, columnY, rowY, originY] = destination.affine;
  const columnScale = Math.round(
    Math.abs(sourceColumnX) >= Math.abs(sourceColumnY)
      ? columnX / sourceColumnX
      : columnY / sourceColumnY
  );
  const rowScale = Math.round(
    Math.abs(sourceRowX) >= Math.abs(sourceRowY) ? rowX / sourceRowX : rowY / sourceRowY
  );
  const scale = [columnScale, rowScale] as const;
  if (
    !scale.every(value => value >= 1 && value <= MAXIMUM_OVERVIEW_SCALE) ||
    !equalOverviewBasis(columnX, sourceColumnX * columnScale) ||
    !equalOverviewBasis(columnY, sourceColumnY * columnScale) ||
    !equalOverviewBasis(rowX, sourceRowX * rowScale) ||
    !equalOverviewBasis(rowY, sourceRowY * rowScale)
  ) {
    return undefined;
  }
  // The local overview starts at source pixel zero. The source affine already carries placement.
  const metadata = makeRasterOverviewMetadata(source, scale, {sourcePixelOrigin: [0, 0]});
  const differenceX = originX - metadata.affine[2];
  const differenceY = originY - metadata.affine[5];
  const determinant = columnX * rowY - rowX * columnY;
  const column = (rowY * differenceX - rowX * differenceY) / determinant;
  const row = (columnX * differenceY - columnY * differenceX) / determinant;
  const columnOffset = Math.round(column);
  const rowOffset = Math.round(row);
  if (
    !Number.isSafeInteger(columnOffset) ||
    !Number.isSafeInteger(rowOffset) ||
    Math.abs(column - columnOffset) > OVERVIEW_ORIGIN_TOLERANCE ||
    Math.abs(row - rowOffset) > OVERVIEW_ORIGIN_TOLERANCE
  ) {
    return undefined;
  }
  return {scale, metadata, columnOffset, rowOffset};
}

function equalOverviewBasis(first: number, second: number): boolean {
  return (
    Number.isFinite(second) &&
    Math.abs(first - second) <=
      OVERVIEW_LINEAR_TOLERANCE * Math.max(Math.abs(first), Math.abs(second))
  );
}

export function getStackRectilinearGrids(
  id: string,
  source: GPURasterMetadata,
  destination: GPURasterMetadata
): {source: GPURasterRectilinearGrid; destination: GPURasterRectilinearGrid} {
  const [sourceColumn, , , , sourceRow] = source.affine;
  for (const [name, grid] of [
    ['sourceGrid', source],
    ['destinationGrid', destination]
  ] as const) {
    const [column, rowX, , columnY, row] = grid.affine;
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' &&
        rowX === 0 &&
        columnY === 0 &&
        Math.sign(column) === Math.sign(sourceColumn) &&
        Math.sign(row) === Math.sign(sourceRow),
      `${name} must be an axis-aligned area grid with the same axis directions for conservative remapping`
    );
  }

  // Reflect both grids on each negative axis. Their origins then become the low edges of
  // Cartesian cells, and advancing native columns/rows still advances the same array index.
  const columnDirection = Math.sign(sourceColumn);
  const rowDirection = Math.sign(sourceRow);
  const reflect = (grid: GPURasterMetadata): GPURasterRectilinearGrid => ({
    width: grid.width,
    height: grid.height,
    origin: [columnDirection * grid.affine[2], rowDirection * grid.affine[5]],
    spacing: [Math.abs(grid.affine[0]), Math.abs(grid.affine[4])]
  });
  return {source: reflect(source), destination: reflect(destination)};
}
