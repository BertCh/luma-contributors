// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDGGSCellBoundaryCapacity} from '@luma.gl/graph/gpu-dggs';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {
  snapshotRasterGrid,
  validateRasterGrid
} from '../../analysis-core/graph-support/raster-grid-metadata';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH,
  getGPURasterCellExchangeParameterValues
} from './raster-cell-exchange-parameters';

/** Matches the fractional distribution stage's maximum zone count. */
const MAXIMUM_CELL_ROWS = 65536;
/** Pixel half-centers must remain representable in float32. */
const MAXIMUM_GRID_DIMENSION = 2 ** 23;

/**
 * Original H3 rows in caller order, each with an independently supplied projected boundary.
 * A ring can be open or include its closing vertex in boundaryCounts. Padding is ignored.
 */
export type GPUH3RasterExchangeCells = {
  cells: GraphDataView<'uint32x2'>;
  /** Defaults to the Arrow order (low word, high word). */
  wordOrder?: 'little-endian' | 'high-low';
  /** Consecutive slots of boundaryStride float32x2 coordinates per H3 cell. */
  boundaries: GraphDataView<'float32x2'>;
  /** Zero for a missing boundary. Counts include closure if present. */
  boundaryCounts: GraphDataView<'uint32'>;
  /** Defaults to the published H3 maximum including closure (11). Range 3 to 11. */
  boundaryStride?: number;
};

/** Check the captured affine before the shared snapshot copies its coefficients. */
export function snapshotExchangeGrid(id: string, grid: GPURasterMetadata): GPURasterMetadata {
  validateRequirement(id, grid !== null && typeof grid === 'object', 'grid must be a raster grid');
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
    Array.isArray(captured.affine) &&
      captured.affine.length === 6 &&
      Array.from(captured.affine).every(Number.isFinite),
    'grid.affine must have six finite coefficients'
  );
  return snapshotRasterGrid(captured);
}

export function snapshotExchangeCells(cells: GPUH3RasterExchangeCells) {
  return captureConstructionFields(cells, [
    'cells',
    'wordOrder',
    'boundaries',
    'boundaryCounts',
    'boundaryStride'
  ]);
}

export function validateExchangeView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'uint32' | 'uint32x2',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

export function validateExchangeCells(id: string, geometry: GPUH3RasterExchangeCells): number {
  const maximumStride = getDGGSCellBoundaryCapacity('h3');
  const stride = geometry.boundaryStride ?? maximumStride;
  validateCapacity(id, 'geometry.boundaryStride', stride, 3, maximumStride);
  validateOption(id, 'geometry.wordOrder', geometry.wordOrder ?? 'little-endian', [
    'little-endian',
    'high-low'
  ]);
  validateExchangeView(id, 'geometry.cells', geometry.cells, 'uint32x2');
  const rowCount = geometry.cells.length;
  validateCapacity(id, 'geometry.cells length', rowCount, 1, MAXIMUM_CELL_ROWS);
  validateExchangeView(
    id,
    'geometry.boundaries',
    geometry.boundaries,
    'float32x2',
    rowCount * stride
  );
  validateExchangeView(id, 'geometry.boundaryCounts', geometry.boundaryCounts, 'uint32', rowCount);
  return stride;
}

export function validateExchangeGrid(
  id: string,
  grid: GPURasterMetadata,
  spatialContext: GPUSpatialContext,
  parameters: GraphDataView<'float32'>
): number {
  const pixelCount = validateRasterGrid(id, grid);
  validateMaximumCount(id, 'grid.width', grid.width, MAXIMUM_GRID_DIMENSION);
  validateMaximumCount(id, 'grid.height', grid.height, MAXIMUM_GRID_DIMENSION);
  validateOption(id, 'grid.pixelInterpretation', grid.pixelInterpretation, ['area', 'point']);
  validateRequirement(
    id,
    spatialContext?.coordinateSpace === 'planar' && spatialContext.metric === 'native',
    'spatialContext must declare planar coordinates and the native metric'
  );
  const crs = grid.coordinateReferenceSystem?.authority?.trim();
  const frame = spatialContext.frame;
  validateRequirement(
    id,
    typeof crs === 'string' && crs.length > 0 && frame?.kind === 'crs' && frame.crs?.trim() === crs,
    'spatialContext.frame.crs must match the projected grid.coordinateReferenceSystem.authority'
  );
  const knownUnit = getKnownGPUSpatialFrameUnit(crs.toUpperCase());
  const declaredUnit = frame.unit ?? knownUnit;
  validateRequirement(
    id,
    knownUnit?.degreesPerUnit === undefined &&
      declaredUnit?.degreesPerUnit === undefined &&
      declaredUnit?.metersPerUnit !== undefined &&
      Number.isFinite(declaredUnit.metersPerUnit) &&
      declaredUnit.metersPerUnit > 0,
    'spatialContext.frame.crs must be projected with a known or declared positive linear unit'
  );
  resolveGPUSpatialContext(id, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    measure: 'area'
  });
  validateExchangeView(id, 'parameters', parameters, 'float32');
  validateCapacity(
    id,
    'parameters length',
    parameters.length,
    GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH
  );
  // A local origin makes the nominal origin finite without changing affine axis validation.
  try {
    getGPURasterCellExchangeParameterValues(grid, [grid.affine[2], grid.affine[5]]);
  } catch (error) {
    throw new Error(`${id} grid.affine must pack finite invertible float32 axes and area`, {
      cause: error
    });
  }
  return pixelCount;
}

export function validateExchangeStatus(
  id: string,
  path: string,
  status: object,
  requiredFields: readonly string[]
): void {
  validateRequirement(id, status !== null && typeof status === 'object', `${path} must be a map`);
  validateStatusFields(
    id,
    status,
    requiredFields,
    key => `${path}.${String(key)} must be one of ${requiredFields.join(', ')}`
  );
}

export function getExchangeInputViews(geometry: GPUH3RasterExchangeCells) {
  return {
    'geometry.cells': geometry.cells,
    'geometry.boundaries': geometry.boundaries,
    'geometry.boundaryCounts': geometry.boundaryCounts
  };
}

/** The adapter writes edge-relative pixel coordinates, so downstream grids use unit area pixels. */
export function getExchangePixelGrid(grid: GPURasterMetadata): GPURasterMetadata {
  return {
    width: grid.width,
    height: grid.height,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
}

export function createExchangeScratchFactory<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string
) {
  return <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> =>
    createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
}
