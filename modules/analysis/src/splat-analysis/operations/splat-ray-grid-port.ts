// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCardinalityPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotSplatRayGridStatus} from './splat-ray-grid-nodes';
import {
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS
} from './splat-voxel-grid';

/** Float32 words of packed ray-grid parameters: origin x, y, z, cell size, support sigma, three reserved. */
export const GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH = 8;

/**
 * Default support of a splat for ray queries, in standard deviations. A response reaches the
 * default `minimumAlpha` of `1 / 255` only within `sqrt(2 ln 255) = 3.329` standard deviations, so
 * at this support no contributing response is clipped.
 */
export const GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA = 3.33;

/** Per-frame numbers of a ray grid. The cell counts are compile-time. */
export type GPUSplatRayGridSettings = {
  /** Scene position of the minimum corner of cell `(0, 0, 0)`. */
  origin: readonly [number, number, number];
  /** Positive cell edge length in scene units. */
  cellSize: number;
  /** Support of each splat in standard deviations. Defaults to `GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA`. */
  supportSigma?: number;
};

/**
 * Packs ray-grid settings into `GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH` float32 words: origin x, y, z
 * (words 0 to 2), cell size (3), support sigma (4), zeros (5 to 7).
 *
 * @param settings Settings to pack.
 * @param id Contributor ID for validation messages.
 */
export function getGPUSplatRayGridParameterValues(
  settings: GPUSplatRayGridSettings,
  id: string = 'gpu-splat-ray-grid'
): Float32Array {
  validateRequirement(id, settings !== undefined && settings !== null, 'settings must be given');
  validateRequirement(
    id,
    settings.origin !== undefined && settings.origin.length === 3,
    'origin must have 3 coordinates'
  );
  const values = new Float32Array(GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH);
  for (let axis = 0; axis < 3; axis++) {
    validateFiniteNumber(id, `origin[${axis}]`, settings.origin[axis] as number);
    values[axis] = settings.origin[axis] as number;
  }
  validateFiniteNumber(id, 'cellSize', settings.cellSize);
  validateRequirement(
    id,
    Math.fround(settings.cellSize) > 0 &&
      Number.isFinite(Math.fround(1 / Math.fround(settings.cellSize))),
    'cellSize must be positive with a finite float32 reciprocal'
  );
  values[3] = settings.cellSize;
  const supportSigma = settings.supportSigma ?? GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA;
  validateFiniteNumber(id, 'supportSigma', supportSigma);
  validateRequirement(id, Math.fround(supportSigma) > 0, 'supportSigma must be positive');
  values[4] = supportSigma;
  return values;
}

/** Status scalars on a readable ray grid. Optional views may be absent on supplied grids. */
export type GPUSplatRayGridStatus = GPUCardinalityPort &
  GPUOverflowStatusPort & {
    /** Splat-cell pairs needed, before clamping to `sceneRows.length`. */
    requiredCount: GPUStatusScalar;
    /** Unmasked rows that are invalid (see `GPUSplatScene`). */
    invalidCount?: GPUStatusScalar;
    /** One when candidate boxes were lost or the grid settings were unusable. */
    candidateOverflow?: GPUStatusScalar;
    /** Valid unmasked rows whose boxes were dropped at the per-row cap or numeric range. */
    unresolvedCount?: GPUStatusScalar;
    /** One when settings are usable and the lists contain all valid unmasked in-grid support. */
    complete?: GPUStatusScalar;
  };

/** Caller-owned views a ray grid writes. */
export type GPUSplatRayGridOutput = {
  /**
   * `cellCount + 1` offsets into `sceneRows`: cell `c` lists rows
   * `sceneRows[cellOffsets[c] .. cellOffsets[c + 1])`, with `c = x + nx * (y + ny * z)`.
   */
  cellOffsets: GraphDataView<'uint32'>;
  /**
   * One value per candidate slot, indexing scene rows. Values ascend within each cell.
   * Its length is the pair capacity. Readable only on `[0, status.count)`.
   */
  sceneRows: GraphDataView<'uint32'>;
  /** Required pair counts, pair overflow and candidate loss, plus any requested diagnostics. */
  status: GPUSplatRayGridStatus & {
    /** One when candidate boxes were lost or the grid settings were unusable. */
    candidateOverflow: GPUStatusScalar;
  };
};

/**
 * Everything a ray query needs to walk a ray grid: the written lists and the shape and settings
 * they were written with. `GPUSplatRayGrid` exposes one as `port`.
 */
export type GPUSplatRayGridPort = Omit<GPUSplatRayGridOutput, 'status'> & {
  /** Supplied loss evidence must be consumed or refused. An absent certificate certifies nothing. */
  status: GPUSplatRayGridStatus;
  /** Cell counts along x, y and z. */
  dimensions: readonly [number, number, number];
  /** Scene rows the lists index. */
  rowCount: number;
  /** The packed settings the grid read (`getGPUSplatRayGridParameterValues`). */
  parameters: GraphDataView<'float32'>;
};

/**
 * Checks the shape of a ray-grid port at a consumer's construction and returns the cell count.
 * When retaining a port for lowering, validate the captured status map that will be bound.
 * Consumers must carry supplied loss evidence into their result or refuse the port.
 *
 * @param id Contributor ID, for the message.
 * @param rayGrid Port to check.
 */
export function validateSplatRayGridPort(id: string, rayGrid: GPUSplatRayGridPort): number {
  validateRequirement(id, rayGrid !== undefined && rayGrid !== null, 'rayGrid must be given');
  validateRequirement(
    id,
    rayGrid.dimensions !== undefined && rayGrid.dimensions.length === 3,
    'rayGrid.dimensions must have 3 axes'
  );
  for (const [axis, dimension] of rayGrid.dimensions.entries()) {
    validateCapacity(
      id,
      `rayGrid.dimensions[${axis}]`,
      dimension,
      1,
      GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
      'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'
    );
  }
  const cellCount = rayGrid.dimensions[0] * rayGrid.dimensions[1] * rayGrid.dimensions[2];
  validateCapacity(
    id,
    'rayGrid cell count',
    cellCount,
    1,
    GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
    'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'
  );
  validateCapacity(id, 'rayGrid.rowCount', rayGrid.rowCount, 0);
  validateSinglePackedView(rayGrid.cellOffsets, ['uint32'], `${id} rayGrid.cellOffsets`);
  validateViewLength(id, 'rayGrid.cellOffsets', rayGrid.cellOffsets, cellCount + 1);
  validateSinglePackedView(rayGrid.sceneRows, ['uint32'], `${id} rayGrid.sceneRows`);
  validateSinglePackedView(rayGrid.parameters, ['float32'], `${id} rayGrid.parameters`);
  validateViewLength(
    id,
    'rayGrid.parameters',
    rayGrid.parameters,
    GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH
  );
  snapshotSplatRayGridStatus(id, rayGrid.status);
  return cellCount;
}
