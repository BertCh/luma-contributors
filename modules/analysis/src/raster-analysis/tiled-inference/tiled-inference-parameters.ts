// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';

export const TILED_INFERENCE_ID = 'tiled-inference';
/** Tile and window-local element indices are WGSL uint32 values. */
export const MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT = 0xffffffff;
/** Bounds the per-pixel prediction validation, blending and argmax loops. */
export const MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT = 384;

export const TILED_INFERENCE_DYNAMIC_CALIBRATION_LENGTH = 4;

export type GPUTiledInferenceBounds = readonly [
  left: number,
  top: number,
  right: number,
  bottom: number
];

export type GPUTiledInferenceBlend = 'none' | 'linear' | 'cosine' | 'gaussian';

export type GPUTiledInferencePlanProps = {
  id?: string;
  grid: GPURasterMetadata;
  tileWidth: number;
  tileHeight: number;
  halo: number;
  /** Radius used to exclude context-unsafe tiles when planning a window. Defaults to zero. */
  receptiveFieldRadius?: number;
};

/**
 * Packs scale and offset. Supplying a raw nodata value adds two words for the sentinel and its
 * enable flag. Pass NaN as the sentinel to disable nodata matching in a four-word buffer.
 */
export function getGPUTiledInferenceCalibrationParameterValues(
  scale = 1,
  offset = 0,
  noDataValue?: number
): Float32Array {
  validateFiniteNumber(TILED_INFERENCE_ID, 'calibration scale', scale);
  validateFiniteNumber(TILED_INFERENCE_ID, 'calibration offset', offset);
  if (noDataValue === undefined) return new Float32Array([scale, offset]);
  if (Number.isNaN(noDataValue)) return new Float32Array([scale, offset, 0, 0]);
  validateFiniteNumber(TILED_INFERENCE_ID, 'calibration noDataValue', Math.fround(noDataValue));
  return new Float32Array([scale, offset, noDataValue, 1]);
}

export type GPUTiledInferenceTile = {
  readonly index: number;
  readonly column: number;
  readonly row: number;
  readonly bounds: GPUTiledInferenceBounds;
  /** Same affine basis and pixel interpretation as the global grid, translated to this tile. */
  readonly grid: Readonly<GPURasterMetadata>;
};

export type GPUTiledInferenceWindow = {
  readonly inputBounds: GPUTiledInferenceBounds;
  readonly outputBounds: GPUTiledInferenceBounds;
  readonly inputGrid: Readonly<GPURasterMetadata>;
  readonly outputGrid: Readonly<GPURasterMetadata>;
  readonly tileCount: number;
  /** Tile axes of the window in the global tile lattice, half-open. */
  readonly tileBounds: GPUTiledInferenceBounds;
};

export type GPUTiledInferencePlan = {
  readonly grid: Readonly<GPURasterMetadata>;
  readonly strideX: number;
  readonly strideY: number;
  readonly tileWidth: number;
  readonly tileHeight: number;
  readonly tileColumns: number;
  readonly tileRows: number;
  readonly tileCount: number;
  /** Context-unsafe border width at an internal tile edge. */
  readonly contextGuard: number;
  /** Resolve a global tile by row-major index without storing an array of tiles. */
  getTile(index: number): GPUTiledInferenceTile;
  /** Find a window's source footprint and contributing tiles on the original global lattice. */
  getWindow(outputBounds?: GPUTiledInferenceBounds): GPUTiledInferenceWindow;
};

/** Plans an immutable global tile lattice. A final tile shifts inward to fit each raster axis. */
export function planGPUTiledInference(
  inputProps: GPUTiledInferencePlanProps
): GPUTiledInferencePlan {
  const props = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'tileWidth',
    'tileHeight',
    'halo',
    'receptiveFieldRadius'
  ]);
  const id = props.id ?? TILED_INFERENCE_ID;
  const maximumAxis = MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT;
  validateRequirement(id, Boolean(props.grid), 'grid must supply raster metadata');
  validateRequirement(
    id,
    Array.isArray(props.grid.affine),
    'grid.affine must contain six finite values'
  );
  validateRequirement(
    id,
    props.grid.levelZeroOrigin === undefined || Array.isArray(props.grid.levelZeroOrigin),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  const grid = snapshotRasterGrid(props.grid);
  validateCapacity(id, 'grid.width', grid.width, 1, maximumAxis);
  validateCapacity(id, 'grid.height', grid.height, 1, maximumAxis);
  validateRequirement(
    id,
    grid.affine.length === 6 && Array.from(grid.affine).every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const determinant = grid.affine[0] * grid.affine[4] - grid.affine[1] * grid.affine[3];
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite nonzero determinant'
  );
  if (grid.level !== undefined)
    validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
  if (grid.levelZeroOrigin !== undefined) {
    validateRequirement(
      id,
      grid.levelZeroOrigin.length === 2 && Array.from(grid.levelZeroOrigin).every(Number.isFinite),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
  }
  validateRequirement(
    id,
    grid.pixelInterpretation === 'point' || grid.pixelInterpretation === 'area',
    'grid.pixelInterpretation must be area or point'
  );
  validateCapacity(id, 'tileWidth', props.tileWidth, 1, maximumAxis);
  validateCapacity(id, 'tileHeight', props.tileHeight, 1, maximumAxis);
  validateCapacity(
    id,
    'halo',
    props.halo,
    0,
    Math.floor((Math.min(props.tileWidth, props.tileHeight) - 1) / 2)
  );

  const {halo} = props;
  const receptiveFieldRadius = props.receptiveFieldRadius ?? 0;
  validateCapacity(id, 'receptiveFieldRadius', receptiveFieldRadius, 0, maximumAxis);
  const contextGuard = Math.min(halo, receptiveFieldRadius);
  const strideX = props.tileWidth - 2 * halo;
  const strideY = props.tileHeight - 2 * halo;
  const tileWidth = Math.min(grid.width, props.tileWidth);
  const tileHeight = Math.min(grid.height, props.tileHeight);
  const finalLeft = grid.width - tileWidth;
  const finalTop = grid.height - tileHeight;
  const tileColumns = Math.ceil(finalLeft / strideX) + 1;
  const tileRows = Math.ceil(finalTop / strideY) + 1;
  const tileCount = tileColumns * tileRows;
  validateCapacity(id, 'grid tile count', tileCount, 1, Number.MAX_SAFE_INTEGER);

  function getWindowGrid(bounds: GPUTiledInferenceBounds): Readonly<GPURasterMetadata> {
    const [left, top, right, bottom] = bounds;
    const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
    const translatedX = originX + columnX * left + rowX * top;
    const translatedY = originY + columnY * left + rowY * top;
    validateRequirement(
      id,
      Number.isFinite(translatedX) && Number.isFinite(translatedY),
      'grid.affine must give finite tile and window origins'
    );
    return Object.freeze({
      ...grid,
      width: right - left,
      height: bottom - top,
      affine: Object.freeze([columnX, rowX, translatedX, columnY, rowY, translatedY] as const),
      // An overview level number does not encode its downsample ratio. The affine is sufficient
      // to locate a translated overview window, so omit levelZeroOrigin when it cannot be derived.
      levelZeroOrigin:
        left === 0 && top === 0
          ? grid.levelZeroOrigin
          : grid.levelZeroOrigin && (grid.level ?? 0) === 0
            ? Object.freeze([
                grid.levelZeroOrigin[0] + left,
                grid.levelZeroOrigin[1] + top
              ] as const)
            : undefined
    });
  }

  return Object.freeze({
    grid,
    strideX,
    strideY,
    tileWidth,
    tileHeight,
    tileColumns,
    tileRows,
    tileCount,
    contextGuard,
    getTile(index: number) {
      validateCapacity(id, 'tile index', index, 0, tileCount - 1);
      const column = index % tileColumns;
      const row = Math.floor(index / tileColumns);
      const left = Math.min(column * strideX, finalLeft);
      const top = Math.min(row * strideY, finalTop);
      const bounds = Object.freeze([left, top, left + tileWidth, top + tileHeight] as const);
      return Object.freeze({index, column, row, bounds, grid: getWindowGrid(bounds)});
    },
    getWindow(bounds: GPUTiledInferenceBounds = [0, 0, grid.width, grid.height]) {
      const [left, top, right, bottom] = bounds;
      validateCapacity(id, 'outputBounds.left', left, 0, grid.width - 1);
      validateCapacity(id, 'outputBounds.top', top, 0, grid.height - 1);
      validateCapacity(id, 'outputBounds.right', right, left + 1, grid.width);
      validateCapacity(id, 'outputBounds.bottom', bottom, top + 1, grid.height);
      const outputBounds = Object.freeze([left, top, right, bottom] as const);
      const [firstColumn, lastColumn] = getIntersectingTileAxis(
        left,
        right,
        tileWidth,
        strideX,
        finalLeft,
        tileColumns,
        contextGuard
      );
      const [firstRow, lastRow] = getIntersectingTileAxis(
        top,
        bottom,
        tileHeight,
        strideY,
        finalTop,
        tileRows,
        contextGuard
      );
      const inputBounds = Object.freeze([
        Math.min(firstColumn * strideX, finalLeft),
        Math.min(firstRow * strideY, finalTop),
        Math.min(lastColumn * strideX, finalLeft) + tileWidth,
        Math.min(lastRow * strideY, finalTop) + tileHeight
      ] as const);
      return Object.freeze({
        inputBounds,
        outputBounds,
        inputGrid: getWindowGrid(inputBounds),
        outputGrid: getWindowGrid(outputBounds),
        tileCount: (lastColumn - firstColumn + 1) * (lastRow - firstRow + 1),
        tileBounds: Object.freeze([firstColumn, firstRow, lastColumn + 1, lastRow + 1] as const)
      });
    }
  });
}

function getIntersectingTileAxis(
  start: number,
  end: number,
  size: number,
  stride: number,
  finalStart: number,
  count: number,
  guard: number
): readonly [first: number, last: number] {
  if (count === 1) return [0, 0];
  // The first tile retains its leading edge and the inward-shifted last tile retains its
  // trailing edge. All other endpoints are regularly spaced after trimming by the guard.
  const first = Math.min(count - 1, Math.max(0, Math.floor((start - size + guard) / stride) + 1));
  const last =
    end > finalStart + guard ? count - 1 : Math.max(0, Math.floor((end - guard - 1) / stride));
  return [first, last];
}
