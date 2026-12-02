// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPURasterContext,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VECTOR_FIELD_TOPOLOGY_ID = 'vector-field-topology';
/** Bounds centre-index addressing and preserves subpixel precision on float32 grid coordinates. */
export const GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_GRID_AXIS = 65535;
/** One 16-byte pair of candidate positions per interpolation cell must fit a core binding. */
export const GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CELL_COUNT =
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / 16;
/** A bilinear cell has at most two isolated roots; each compact position row occupies 8 bytes. */
export const GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT =
  2 * GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CELL_COUNT;
/** Length of the packed float32 affine, tolerance and row-edge parameter view. */
export const GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH = 10;
/** Relative Jacobian tolerance must stay small enough to distinguish the six point classes. */
export const GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE = 0.01;

/** Settings written to the per-frame parameter view. */
export type GPUVectorFieldTopologySettings = {
  /**
   * Dimensionless guard on the determinant and trace after normalizing the Jacobian by its
   * largest absolute entry. Defaults to 1e-6. A determinant within the guard is unresolved.
   * A complex pair with absolute trace within the guard is classified as a centre.
   */
  degeneracyTolerance?: number;
  /** Controls ground spacing. Use the same mode as the contributor, defaulting to uniform. */
  cellSizeMode?: GPURasterCellSizeMode;
};

export function validateVectorFieldTopologyGrid(
  id: string,
  metadata: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
) {
  validateRequirement(
    id,
    metadata !== null && typeof metadata === 'object',
    'grid must be raster metadata'
  );
  const captured = captureConstructionFields(metadata, [
    'width',
    'height',
    'affine',
    'pixelInterpretation'
  ]);
  validateRequirement(
    id,
    Array.isArray(captured.affine) && captured.affine.length === 6,
    'grid.affine must contain six finite values'
  );
  const grid = {
    ...captured,
    affine: Object.freeze([...captured.affine]) as GPURasterMetadata['affine']
  };
  validateCapacity(id, 'grid.width', grid.width, 2, GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_GRID_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 2, GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_GRID_AXIS);
  validateCapacity(
    id,
    'grid interpolation cell count',
    (grid.width - 1) * (grid.height - 1),
    1,
    GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CELL_COUNT
  );
  const context = resolveGPURasterContext(id, {grid, cellSizeMode});
  const {northEdge, southEdge} = context.georeference;
  validateFiniteNumber(id, 'grid.affine first row edge', northEdge);
  validateFiniteNumber(id, 'grid.affine last row edge', southEdge);
  if (cellSizeMode === 'geographic') {
    const centerShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
    const packedOrigin = context.parameterValues[1];
    const packedRowStep = context.parameterValues[5];
    const packedFirstEdge = Math.fround(northEdge);
    const packedLastEdge = Math.fround(southEdge);
    const withinLatitudeBounds = [0, grid.height - 1].every(row => {
      const sampleRow = row + centerShift;
      const affineLatitude = grid.affine[5] + grid.affine[4] * sampleRow;
      const packedLatitude = Math.fround(packedOrigin + Math.fround(packedRowStep * sampleRow));
      const fraction = Math.fround((row + 0.5) / grid.height);
      const groundLatitude = Math.fround(
        Math.fround(packedFirstEdge * Math.fround(1 - fraction)) +
          Math.fround(packedLastEdge * fraction)
      );
      return [affineLatitude, packedLatitude, groundLatitude].every(
        latitude => Math.abs(latitude) < 90
      );
    });
    validateRequirement(
      id,
      withinLatitudeBounds,
      'grid.affine sample row latitudes must be strictly between -90 and 90 degrees in geographic cellSizeMode'
    );
  }
  return {...context, grid};
}

/**
 * Packs `[originX, originY, columnX, rowX, columnY, rowY, determinant, degeneracyTolerance,
 * firstRowEdge, lastRowEdge]`. Update the buffer with this packer when affine or tolerance changes.
 * Width, height, pixel interpretation and cell size mode must match the compiled contributor.
 */
export function getGPUVectorFieldTopologyParameterValues(
  settings: GPUVectorFieldTopologySettings,
  grid: GPURasterMetadata
): Float32Array {
  const tolerance = settings.degeneracyTolerance ?? 1e-6;
  validateFiniteNumber(
    VECTOR_FIELD_TOPOLOGY_ID,
    'degeneracyTolerance',
    tolerance,
    0,
    GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE
  );
  const {parameterValues, georeference} = validateVectorFieldTopologyGrid(
    VECTOR_FIELD_TOPOLOGY_ID,
    grid,
    settings.cellSizeMode ?? 'uniform'
  );
  const parameters = new Float32Array(GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH);
  parameters.set(parameterValues);
  parameters.set([tolerance, georeference.northEdge, georeference.southEdge], 7);
  return parameters;
}

/** Critical-point class codes in the `classes` view. */
export const GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS = Object.freeze({
  source: 1,
  sink: 2,
  saddle: 3,
  centre: 4,
  spiralSource: 5,
  spiralSink: 6
} as const);
