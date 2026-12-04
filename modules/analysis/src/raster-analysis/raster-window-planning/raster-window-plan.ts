// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPURasterMetadata,
  GPURasterPixelBounds,
  GPURasterTileHaloRequest
} from '@luma.gl/graph/gpu-raster';
import {
  RASTER_GRID_MAXIMUM_CELL_COUNT,
  translateRasterGridAffine,
  translateRasterGridWindow
} from '../../analysis-core/graph-support/raster-grid-metadata';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  captureRasterWindowByteModel,
  publishRasterWindowByteLengths,
  type RasterWindowBandLayout,
  type RasterWindowByteLengths,
  type RasterWindowInputBandLayout,
  type RasterWindowScratchLayout
} from './raster-window-byte-layout';

const RASTER_WINDOW_PLAN_ID = 'raster-window-plan';
/** Matches the uint32 address space of published resident raster windows. */
const MAXIMUM_WINDOW_AXIS = RASTER_GRID_MAXIMUM_CELL_COUNT;

export type RasterWindowPlanProps = {
  readonly id?: string;
  readonly grid: GPURasterMetadata;
  /** Complete receptive field in level pixels, symmetric or [horizontal, vertical]. Default 0. */
  readonly halo?: number | readonly [horizontal: number, vertical: number];
  /** Maximum total declared resident bytes, including all requested slots and shared bytes. */
  readonly maximumByteLength: number;
  /** Defaults to one. Every requested slot is reserved even when there are fewer windows. */
  readonly concurrentSlots?: number;
  /** Live allocations shared by the slots, charged once. Defaults to zero. */
  readonly sharedByteLength?: number;
  /** Optional operator/device caps for core dimensions before clipping the final row and column. */
  readonly maximumCoreWidth?: number;
  readonly maximumCoreHeight?: number;
  /** Allocation for input values and validity. Defaults to 'clipped'. */
  readonly inputLayout?: 'clipped' | 'padded';
  readonly input: RasterWindowInputBandLayout;
  /** Destination values/validity for owned core cells. */
  readonly output?: RasterWindowBandLayout;
  /** Temporary allocations private to each slot, including any full input-sized outputs. */
  readonly scratch?: RasterWindowScratchLayout;
  /** Additional staging for core readback; omit when no readback is needed. */
  readonly readback?: RasterWindowBandLayout;
};

export type RasterWindow = {
  readonly index: number;
  readonly column: number;
  readonly row: number;
  /** Half-open level pixel bounds in the original grid, in affine row order. */
  readonly corePixelBounds: GPURasterPixelBounds;
  readonly availablePixelBounds: GPURasterPixelBounds;
  /** The logical input before clipping, which may extend beyond the dataset. */
  readonly paddedPixelBounds: GPURasterPixelBounds;
  readonly padding: readonly [left: number, top: number, right: number, bottom: number];
  /** Core origin in the allocation selected by inputLayout. */
  readonly coreOffsetInInput: readonly [column: number, row: number];
  readonly coreGrid: Readonly<GPURasterMetadata>;
  /** Clipped input grid. */
  readonly inputGrid: Readonly<GPURasterMetadata>;
  /** Logical grid including virtual padding, even when allocated inputs are clipped. */
  readonly paddedInputGrid: Readonly<GPURasterMetadata>;
  /** Present when input.bandIds binds the request to the budgeted bands. */
  readonly haloRequest?: GPURasterTileHaloRequest & {readonly bandIds: readonly string[]};
  readonly byteLengths: RasterWindowByteLengths;
};

export type RasterWindowPlan = {
  readonly grid: Readonly<GPURasterMetadata>;
  readonly inputLayout: 'clipped' | 'padded';
  readonly concurrentSlots: number;
  readonly sharedByteLength: number;
  readonly coreWidth: number;
  readonly coreHeight: number;
  readonly windowColumns: number;
  readonly windowRows: number;
  readonly windowCount: number;
  /** Conservative per-slot reservation. Individual windows report their exact charges. */
  readonly reservedSlotByteLengths: RasterWindowByteLengths;
  /** Covers any mix of windows using all reserved slots. */
  readonly reservedByteLength: number;
  /** Resolve an owned window by row-major index, using constant memory. */
  getWindow(index: number): RasterWindow;
};

/**
 * Plans disjoint owned cores and the clipped source coverage for a bounded stencil.
 * All options are fixed at planning time. Callers own source reads, padding, allocations,
 * device-specific binding checks, scheduling, and publication. The plan retains only metadata.
 */
export function planRasterWindows(inputProps: RasterWindowPlanProps): RasterWindowPlan {
  const props = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'halo',
    'maximumByteLength',
    'concurrentSlots',
    'sharedByteLength',
    'maximumCoreWidth',
    'maximumCoreHeight',
    'inputLayout',
    'input',
    'output',
    'scratch',
    'readback'
  ]);
  const {
    id = RASTER_WINDOW_PLAN_ID,
    halo = 0,
    maximumByteLength,
    concurrentSlots = 1,
    sharedByteLength = 0,
    maximumCoreWidth = MAXIMUM_WINDOW_AXIS,
    maximumCoreHeight = MAXIMUM_WINDOW_AXIS,
    inputLayout = 'clipped'
  } = props;
  const grid = captureWindowGrid(id, props.grid);
  const {width, height} = grid;
  const radii = typeof halo === 'number' ? [halo, halo] : halo;
  validateRequirement(
    id,
    Array.isArray(radii) && radii.length === 2,
    'halo must be a radius or two axis radii'
  );
  const [horizontalHalo, verticalHalo] = radii;
  validateCapacity(id, 'halo horizontal radius', horizontalHalo, 0, MAXIMUM_WINDOW_AXIS);
  validateCapacity(id, 'halo vertical radius', verticalHalo, 0, MAXIMUM_WINDOW_AXIS);
  validateCapacity(id, 'maximumByteLength', maximumByteLength, 1, Number.MAX_SAFE_INTEGER);
  validateCapacity(id, 'concurrentSlots', concurrentSlots, 1, Number.MAX_SAFE_INTEGER);
  validateCapacity(id, 'sharedByteLength', sharedByteLength, 0, Number.MAX_SAFE_INTEGER);
  validateCapacity(id, 'maximumCoreWidth', maximumCoreWidth, 1, MAXIMUM_WINDOW_AXIS);
  validateCapacity(id, 'maximumCoreHeight', maximumCoreHeight, 1, MAXIMUM_WINDOW_AXIS);
  validateRequirement(
    id,
    inputLayout === 'clipped' || inputLayout === 'padded',
    "inputLayout must be 'clipped' or 'padded'"
  );
  const {bandIds, getByteLengths} = captureRasterWindowByteModel(id, props);
  const requestedSlots = BigInt(concurrentSlots);
  const sharedBytes = BigInt(sharedByteLength);
  const budget = BigInt(maximumByteLength);

  function getSlotReservation(coreWidth: number, coreHeight: number) {
    const paddedWidth = coreWidth + 2 * horizontalHalo;
    const paddedHeight = coreHeight + 2 * verticalHalo;
    // Each clipped dimension can be no larger than either its padded dimension or the grid.
    // This envelope is monotone in the candidate size even when actual edge clipping changes.
    const clippedCellCount = Math.min(width, paddedWidth) * Math.min(height, paddedHeight);
    const inputCellCount = inputLayout === 'padded' ? paddedWidth * paddedHeight : clippedCellCount;
    if (inputCellCount > RASTER_GRID_MAXIMUM_CELL_COUNT) return undefined;
    return getByteLengths(inputCellCount, clippedCellCount, coreWidth * coreHeight);
  }

  const minimumSlot = getSlotReservation(1, 1);
  validateRequirement(
    id,
    minimumSlot !== undefined,
    `halo and inputLayout must fit a one-cell core within ${RASTER_GRID_MAXIMUM_CELL_COUNT} input cells`
  );
  const minimumBytes = sharedBytes + minimumSlot.totalByteLength * requestedSlots;
  validateRequirement(
    id,
    minimumBytes <= budget,
    `maximumByteLength must be at least ${minimumBytes} bytes for one-cell cores across ${concurrentSlots} concurrent slots`
  );

  function fits(coreWidth: number, coreHeight: number): boolean {
    const slot = getSlotReservation(coreWidth, coreHeight);
    return slot !== undefined && sharedBytes + slot.totalByteLength * requestedSlots <= budget;
  }

  const widthLimit = Math.min(width, maximumCoreWidth);
  const heightLimit = Math.min(height, maximumCoreHeight);
  const side = getMaximumFittingLength(1, Math.min(widthLimit, heightLimit), length =>
    fits(length, length)
  );
  const widthFirstCoreWidth = getMaximumFittingLength(side, widthLimit, length =>
    fits(length, side)
  );
  const widthFirstCoreHeight = getMaximumFittingLength(side, heightLimit, length =>
    fits(widthFirstCoreWidth, length)
  );
  let lattice = getWindowLattice(width, height, widthFirstCoreWidth, widthFirstCoreHeight);
  if (lattice.windowCount > Number.MAX_SAFE_INTEGER) {
    // An equally affordable orientation can avoid an extra strip of ragged windows.
    const heightFirstCoreHeight = getMaximumFittingLength(side, heightLimit, length =>
      fits(side, length)
    );
    const heightFirstCoreWidth = getMaximumFittingLength(side, widthLimit, length =>
      fits(length, heightFirstCoreHeight)
    );
    lattice = getWindowLattice(width, height, heightFirstCoreWidth, heightFirstCoreHeight);
  }
  const {coreWidth, coreHeight, windowColumns, windowRows, windowCount} = lattice;
  validateCapacity(
    id,
    'windowCount derived from grid and maximumByteLength',
    windowCount,
    1,
    Number.MAX_SAFE_INTEGER
  );
  validateWindowOrigins(
    id,
    grid.affine,
    (windowColumns - 1) * coreWidth,
    (windowRows - 1) * coreHeight,
    horizontalHalo,
    verticalHalo
  );
  const reservation = getSlotReservation(coreWidth, coreHeight)!;

  const stages = Object.freeze([
    Object.freeze({
      requiredHalo: Math.max(horizontalHalo, verticalHalo),
      horizontalRadius: horizontalHalo,
      verticalRadius: verticalHalo
    })
  ]);

  return Object.freeze({
    grid,
    inputLayout,
    concurrentSlots,
    sharedByteLength,
    coreWidth,
    coreHeight,
    windowColumns,
    windowRows,
    windowCount,
    reservedSlotByteLengths: publishRasterWindowByteLengths(reservation),
    reservedByteLength: Number(sharedBytes + reservation.totalByteLength * requestedSlots),
    getWindow(index: number): RasterWindow {
      validateCapacity(id, 'window index', index, 0, windowCount - 1);
      const column = index % windowColumns;
      const row = Math.floor(index / windowColumns);
      const left = column * coreWidth;
      const top = row * coreHeight;
      const right = Math.min(width, left + coreWidth);
      const bottom = Math.min(height, top + coreHeight);
      const corePixelBounds = Object.freeze([left, top, right, bottom] as const);
      const paddedPixelBounds = Object.freeze([
        left - horizontalHalo,
        top - verticalHalo,
        right + horizontalHalo,
        bottom + verticalHalo
      ] as const);
      const availablePixelBounds = Object.freeze([
        Math.max(0, paddedPixelBounds[0]),
        Math.max(0, paddedPixelBounds[1]),
        Math.min(width, paddedPixelBounds[2]),
        Math.min(height, paddedPixelBounds[3])
      ] as const);
      const padding = Object.freeze([
        availablePixelBounds[0] - paddedPixelBounds[0],
        availablePixelBounds[1] - paddedPixelBounds[1],
        paddedPixelBounds[2] - availablePixelBounds[2],
        paddedPixelBounds[3] - availablePixelBounds[3]
      ] as const);
      const coreGrid = translateRasterGridWindow(grid, corePixelBounds);
      const inputGrid = translateRasterGridWindow(grid, availablePixelBounds);
      const paddedInputGrid = translateRasterGridWindow(grid, paddedPixelBounds);
      const inputBounds = inputLayout === 'padded' ? paddedPixelBounds : availablePixelBounds;
      const allocatedGrid = inputLayout === 'padded' ? paddedInputGrid : inputGrid;
      const byteLengths = publishRasterWindowByteLengths(
        getByteLengths(
          allocatedGrid.width * allocatedGrid.height,
          inputGrid.width * inputGrid.height,
          coreGrid.width * coreGrid.height
        )
      );
      return Object.freeze({
        index,
        column,
        row,
        corePixelBounds,
        availablePixelBounds,
        paddedPixelBounds,
        padding,
        coreOffsetInInput: Object.freeze([left - inputBounds[0], top - inputBounds[1]] as const),
        coreGrid,
        inputGrid,
        paddedInputGrid,
        haloRequest:
          bandIds &&
          Object.freeze({
            level: grid.level ?? 0,
            pixelBounds: corePixelBounds,
            coordinateSpace: 'level' as const,
            bandIds,
            stages
          }),
        byteLengths
      });
    }
  });
}

function captureWindowGrid(id: string, rawGrid: GPURasterMetadata): Readonly<GPURasterMetadata> {
  validateRequirement(
    id,
    rawGrid != null && typeof rawGrid === 'object',
    'grid must supply raster metadata'
  );
  const captured = captureConstructionFields(rawGrid, [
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
    Array.isArray(captured.affine),
    'grid.affine must contain six finite values'
  );
  validateRequirement(
    id,
    captured.levelZeroOrigin === undefined || Array.isArray(captured.levelZeroOrigin),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  const grid = snapshotRasterGrid(captured);
  freezeWindowProjectionJson(grid.coordinateReferenceSystem?.projectionJson);
  validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_WINDOW_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_WINDOW_AXIS);
  validateRequirement(
    id,
    grid.affine.length === 6 && grid.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const determinant = grid.affine[0] * grid.affine[4] - grid.affine[1] * grid.affine[3];
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine determinant must be finite and nonzero'
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  if (grid.level !== undefined) {
    validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
  }
  validateRequirement(
    id,
    grid.levelZeroOrigin === undefined ||
      (grid.levelZeroOrigin.length === 2 && grid.levelZeroOrigin.every(Number.isFinite)),
    'grid.levelZeroOrigin must contain two finite coordinates'
  );
  return grid;
}

/** The shared snapshot has already cloned this JSON, so freezing it cannot affect caller data. */
function freezeWindowProjectionJson(value: unknown): void {
  if (value === null || typeof value !== 'object') return;
  for (const child of Object.values(value)) freezeWindowProjectionJson(child);
  Object.freeze(value);
}

function getWindowLattice(width: number, height: number, coreWidth: number, coreHeight: number) {
  const windowColumns = Math.ceil(width / coreWidth);
  const windowRows = Math.ceil(height / coreHeight);
  return {
    coreWidth,
    coreHeight,
    windowColumns,
    windowRows,
    windowCount: windowColumns * windowRows
  };
}

function validateWindowOrigins(
  id: string,
  affine: GPURasterMetadata['affine'],
  lastCoreLeft: number,
  lastCoreTop: number,
  horizontalHalo: number,
  verticalHalo: number
): void {
  // The core and padded origin lattices each attain all four corners of their own envelope.
  // Clipped origins lie inside the core envelope. Use the translation's actual arithmetic order.
  for (const [firstColumn, firstRow] of [
    [0, 0],
    [-horizontalHalo, -verticalHalo]
  ]) {
    for (const column of [firstColumn, firstColumn + lastCoreLeft]) {
      for (const row of [firstRow, firstRow + lastCoreTop]) {
        const translated = translateRasterGridAffine(affine, column, row);
        validateRequirement(
          id,
          Number.isFinite(translated[2]) && Number.isFinite(translated[5]),
          'grid.affine must yield finite core, clipped and padded window origins'
        );
      }
    }
  }
}

function getMaximumFittingLength(
  minimum: number,
  maximum: number,
  fitsLength: (candidate: number) => boolean
): number {
  while (minimum < maximum) {
    const candidate = Math.ceil((minimum + maximum) / 2);
    if (fitsLength(candidate)) minimum = candidate;
    else maximum = candidate - 1;
  }
  return minimum;
}
