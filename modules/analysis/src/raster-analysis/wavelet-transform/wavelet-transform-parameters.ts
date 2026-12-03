// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';

export const WAVELET_TRANSFORM_ID = 'raster-wavelet-transform';

/** Shape of the level's approximation rectangle at the top left of the coefficient atlas. */
export type GPURasterWaveletLevel = Readonly<{
  /** Zero identifies the original resolution. */
  level: number;
  width: number;
  height: number;
}>;

/** Layout of the fixed-size, row-major coefficient atlas. */
export type GPURasterWaveletLayout = Readonly<{
  /** Row stride in signed 32-bit elements, shared by all subbands. */
  rowStride: number;
  /** Required element count of the coefficient atlas. */
  length: number;
  /** Original dimensions followed by successive low-low rectangle dimensions. */
  levels: readonly GPURasterWaveletLevel[];
}>;

/**
 * Computes the coefficient atlas layout for a zero-origin reversible CDF 5/3 transform.
 *
 * Decomposition level `L` splits the rectangle at `levels[L - 1]` at column and row
 * `levels[L].width` and `levels[L].height`. Its top-left, top-right, bottom-left and
 * bottom-right rectangles are LL, HL, LH and HH respectively (horizontal band first).
 * Finer detail bands stay in place while subsequent levels split only the LL rectangle.
 */
export function getGPURasterWaveletLayout(
  grid: GPURasterMetadata,
  levelCount: number
): GPURasterWaveletLayout {
  const captured = captureRasterWaveletGrid(WAVELET_TRANSFORM_ID, grid);
  return buildRasterWaveletLayout(WAVELET_TRANSFORM_ID, captured, levelCount);
}

export function captureRasterWaveletGrid(
  id: string,
  grid: GPURasterMetadata
): Readonly<GPURasterMetadata> {
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must be a raster metadata object'
  );
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(captured.affine) && captured.affine.length === 6,
    'grid.affine must be an array of six finite coefficients'
  );
  validateRequirement(
    id,
    captured.levelZeroOrigin === undefined || Array.isArray(captured.levelZeroOrigin),
    'grid.levelZeroOrigin must contain two finite coordinates or be omitted'
  );
  return snapshotRasterGrid(captured);
}

function validateWaveletAffineDeterminant(
  id: string,
  path: string,
  affine: GPURasterMetadata['affine']
): void {
  const [columnX, rowX, , columnY, rowY] = affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    `${path} must be invertible with a finite, nonzero determinant`
  );
}

export function buildRasterWaveletLayout(
  id: string,
  grid: Readonly<GPURasterMetadata>,
  levelCount: number
): GPURasterWaveletLayout {
  const length = validateRasterGrid(id, grid);
  validateWaveletAffineDeterminant(id, 'grid.affine', grid.affine);
  validateOption(id, 'grid.pixelInterpretation', grid.pixelInterpretation, ['area', 'point']);
  if (grid.level !== undefined) {
    validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
  }
  const {levelZeroOrigin} = grid;
  validateRequirement(
    id,
    levelZeroOrigin === undefined ||
      (levelZeroOrigin.length === 2 && levelZeroOrigin.every(Number.isFinite)),
    'grid.levelZeroOrigin must contain two finite coordinates or be omitted'
  );
  // Stop once both axes have length one. An axis that gets there first is copied unchanged.
  const maximumLevelCount = Math.ceil(Math.log2(Math.max(grid.width, grid.height)));
  validateCapacity(id, 'levelCount', levelCount, 0, maximumLevelCount);
  const levels = Array.from({length: levelCount + 1}, (_, level) =>
    Object.freeze({
      level,
      width: Math.ceil(grid.width / 2 ** level),
      height: Math.ceil(grid.height / 2 ** level)
    })
  );
  return Object.freeze({rowStride: grid.width, length, levels: Object.freeze(levels)});
}

/** The coarse grid's first sample is anchored to the source's first sample. */
export function getRasterWaveletReconstructionGrid(
  id: string,
  grid: Readonly<GPURasterMetadata>,
  shape: GPURasterWaveletLevel
): Readonly<GPURasterMetadata> {
  if (shape.level === 0) return grid;
  const scale = 2 ** shape.level;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const centerShift = grid.pixelInterpretation === 'area' ? (1 - scale) / 2 : 0;
  const affine = Object.freeze([
    scale * columnX,
    scale * rowX,
    originX + centerShift * columnX + centerShift * rowX,
    scale * columnY,
    scale * rowY,
    originY + centerShift * columnY + centerShift * rowY
  ] as const);
  validateRequirement(
    id,
    affine.every(Number.isFinite),
    'reconstructionGrid.affine must contain six finite coefficients'
  );
  validateWaveletAffineDeterminant(id, 'reconstructionGrid.affine', affine);
  const level = (grid.level ?? 0) + shape.level;
  validateCapacity(id, 'reconstructionGrid.level', level, 0, Number.MAX_SAFE_INTEGER);
  return Object.freeze({
    ...grid,
    width: shape.width,
    height: shape.height,
    level,
    affine
  });
}
