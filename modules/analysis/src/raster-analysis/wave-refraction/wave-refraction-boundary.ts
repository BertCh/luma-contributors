// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement, validateViewLength} from '@luma-contributors/analysis/analysis-core';
import {validateRasterGrid, validateRasterReprojectionCRS} from '../raster-band-utils';
import {validateWaveRefractionGrid, WAVE_REFRACTION_ID} from './wave-refraction-parameters';

/** Treat float32 roundoff in the bearing of a tangent ray as zero inflow. @internal */
export const WAVE_BOUNDARY_MINIMUM_INWARD_COSINE = 1e-6;

/**
 * Ignore moments below eight float32 roundoff units relative to the sampled energy,
 * plus up to two legacy Q30 quanta. Cap the quantum allowance at 1/1024 of energy
 * so a weak, coherent Q48 sea keeps its direction.
 */
const BOUNDARY_MINIMUM_CONCENTRATION = 8 * 2 ** -23;
const BOUNDARY_MOMENT_ROUNDOFF = 2 ** -29;
const BOUNDARY_MAXIMUM_QUANTISATION_ALLOWANCE = 2 ** -10;

/**
 * Reject coordinates whose estimated float64 uncertainty exceeds this fraction of the smaller
 * cell. At large origins a broad allowance could otherwise accept a real footprint overhang.
 */
const MAXIMUM_FOOTPRINT_ROUNDOFF = 1 / 64;

function getFootprintTolerance(
  parentOrigin: number,
  parentSize: number,
  parentCount: number,
  childOrigin: number,
  childSize: number,
  childCount: number
): number {
  // The subtraction of the projected origins already carries world-coordinate roundoff.
  return (
    (4 *
      Number.EPSILON *
      Math.max(
        Math.abs(parentOrigin) + Math.abs(parentSize * parentCount),
        Math.abs(childOrigin) + Math.abs(childSize * childCount)
      )) /
    Math.abs(parentSize)
  );
}

/** CPU equivalents of the packed boundary views. */
export type CPUWaveRefractionBoundary = {
  /** Energy relative to the train's reference energy, in perimeter order. */
  energyRatio: Float32Array;
  /** Direction the waves come from, clockwise from grid north in degrees, in perimeter order. */
  directionFromDegrees: Float32Array;
};

/** Number of unique perimeter cells. The caller validates the grid dimensions. @internal */
export function getWaveBoundaryCellCount(
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
): number {
  return 2 * (grid.width + grid.height) - 4;
}

/**
 * Maps perimeter slots to row-major cell indices. Starts at (0, 0) and moves along the first row
 * toward increasing columns, down the last column, back along the last row, and up the first
 * column. Corners appear once. The returned array's length is the perimeter cell count.
 */
export function getWaveBoundaryCellIndices(grid: GPURasterMetadata): Uint32Array {
  validateRasterGrid(WAVE_REFRACTION_ID, grid);
  const {width, height} = grid;
  validateRequirement(
    WAVE_REFRACTION_ID,
    width >= 2 && height >= 2,
    'grid must have at least two cells on each axis for a perimeter'
  );
  const indices = new Uint32Array(getWaveBoundaryCellCount(grid));
  let slot = 0;
  for (let column = 0; column < width; column++) indices[slot++] = column;
  for (let row = 1; row < height; row++) indices[slot++] = row * width + width - 1;
  for (let column = width - 2; column >= 0; column--) {
    indices[slot++] = (height - 1) * width + column;
  }
  for (let row = height - 2; row > 0; row--) indices[slot++] = row * width;
  return indices;
}

/** Read-back parent wave fields sampled by {@link sampleWaveBoundaryFromParent}. */
export type WaveBoundaryParent = {
  grid: GPURasterMetadata;
  energyRatio: Float32Array;
  /** Packed float32x2 energy-weighted mean travel vector in grid axes. */
  direction: Float32Array;
  validity?: Uint32Array;
};

/**
 * Builds the child perimeter arrays by bilinearly sampling parent energy and directional moments.
 * Dry cells and cells with non-finite directions contribute zero. Finite zero moments
 * contribute energy. At the outer half-cell of the parent the nearest centre is used.
 * Samples with no energy or no resolvable mean direction launch no child rays.
 * Both grids must use the same metre CRS and axis orientation, and the child must fit inside the
 * parent's pixel footprint at sufficient float64 coordinate precision.
 */
export function sampleWaveBoundaryFromParent(
  parent: WaveBoundaryParent,
  childGrid: GPURasterMetadata
): CPUWaveRefractionBoundary {
  const id = WAVE_REFRACTION_ID;
  const parentGrid = parent.grid;
  const parentCount = validateRasterGrid(id, parentGrid);
  validateWaveRefractionGrid(id, parentGrid);
  validateWaveRefractionGrid(id, childGrid);
  const childIndices = getWaveBoundaryCellIndices(childGrid);
  validateRequirement(
    id,
    parentGrid.width >= 2 && parentGrid.height >= 2,
    'parent.grid must have at least two cells on each axis for bilinear sampling'
  );
  validateRasterReprojectionCRS(id, parentGrid, childGrid, false);
  validateViewLength(id, 'parent.energyRatio', parent.energyRatio, parentCount);
  validateViewLength(id, 'parent.direction', parent.direction, 2 * parentCount);
  if (parent.validity) validateViewLength(id, 'parent.validity', parent.validity, parentCount);

  const [parentColumnSize, , parentOriginX, , parentRowSize, parentOriginY] = parentGrid.affine;
  const [childColumnSize, , childOriginX, , childRowSize, childOriginY] = childGrid.affine;
  validateRequirement(
    id,
    Math.sign(parentRowSize) === Math.sign(childRowSize),
    'childGrid axis orientation must match parent.grid'
  );

  const parentCentre = parentGrid.pixelInterpretation === 'area' ? 0.5 : 0;
  const childCentre = childGrid.pixelInterpretation === 'area' ? 0.5 : 0;
  const columnScale = childColumnSize / parentColumnSize;
  const rowScale = childRowSize / parentRowSize;
  const firstColumn =
    (childOriginX - parentOriginX) / parentColumnSize + childCentre * columnScale - parentCentre;
  const firstRow =
    (childOriginY - parentOriginY) / parentRowSize + childCentre * rowScale - parentCentre;
  const {width, height} = parentGrid;
  // Allow roundoff in the affine conversion at coincident edges, in parent cell units.
  const columnTolerance = getFootprintTolerance(
    parentOriginX,
    parentColumnSize,
    width,
    childOriginX,
    childColumnSize,
    childGrid.width
  );
  const rowTolerance = getFootprintTolerance(
    parentOriginY,
    parentRowSize,
    height,
    childOriginY,
    childRowSize,
    childGrid.height
  );
  validateRequirement(
    id,
    columnTolerance <= MAXIMUM_FOOTPRINT_ROUNDOFF * Math.min(1, columnScale) &&
      rowTolerance <= MAXIMUM_FOOTPRINT_ROUNDOFF * Math.min(1, rowScale),
    'childGrid coordinate precision cannot establish containment in parent.grid'
  );
  validateRequirement(
    id,
    firstColumn - 0.5 * columnScale >= -0.5 - columnTolerance &&
      firstColumn + (childGrid.width - 0.5) * columnScale <= width - 0.5 + columnTolerance &&
      firstRow - 0.5 * rowScale >= -0.5 - rowTolerance &&
      firstRow + (childGrid.height - 0.5) * rowScale <= height - 0.5 + rowTolerance,
    'childGrid extent must be within the parent.grid pixel footprint'
  );

  const energyRatio = new Float32Array(childIndices.length);
  const directionFromDegrees = new Float32Array(childIndices.length);
  const northSign = Math.sign(parentRowSize);
  for (let slot = 0; slot < childIndices.length; slot++) {
    const childCell = childIndices[slot];
    const column = Math.min(
      Math.max(firstColumn + (childCell % childGrid.width) * columnScale, 0),
      width - 1
    );
    const row = Math.min(
      Math.max(firstRow + Math.floor(childCell / childGrid.width) * rowScale, 0),
      height - 1
    );
    const baseColumn = Math.min(Math.floor(column), width - 2);
    const baseRow = Math.min(Math.floor(row), height - 2);
    const fractionColumn = column - baseColumn;
    const fractionRow = row - baseRow;
    let energy = 0;
    let directionColumn = 0;
    let directionRow = 0;
    for (let corner = 0; corner < 4; corner++) {
      const cell = (baseRow + (corner >> 1)) * width + baseColumn + (corner & 1);
      const cellEnergy = parent.energyRatio[cell];
      if (!(cellEnergy > 0 && Number.isFinite(cellEnergy)) || parent.validity?.[cell] === 0)
        continue;
      const travelColumn = parent.direction[2 * cell];
      const travelRow = parent.direction[2 * cell + 1];
      if (!Number.isFinite(travelColumn) || !Number.isFinite(travelRow)) continue;
      const weight =
        (corner & 1 ? fractionColumn : 1 - fractionColumn) *
        (corner & 2 ? fractionRow : 1 - fractionRow);
      const contribution = weight * cellEnergy;
      energy += contribution;
      directionColumn += contribution * travelColumn;
      directionRow += contribution * travelRow;
    }
    const momentTolerance =
      energy * BOUNDARY_MINIMUM_CONCENTRATION +
      Math.min(BOUNDARY_MOMENT_ROUNDOFF, energy * BOUNDARY_MAXIMUM_QUANTISATION_ALLOWANCE);
    if (Math.hypot(directionColumn, directionRow) > momentTolerance) {
      energyRatio[slot] = energy;
      const bearing = (Math.atan2(-directionColumn, -directionRow * northSign) * 180) / Math.PI;
      directionFromDegrees[slot] = (bearing + 360) % 360;
    }
  }
  return {energyRatio, directionFromDegrees};
}
