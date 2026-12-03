// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  writeRasterGridParameterValues,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRunoffGrid} from '../surface-runoff/terrain-surface-runoff-parameters';

export const SEDIMENT_OPERATION = 'GPUTerrainSedimentTransport';
// Bounds three words per staggered face to at most 96 MiB on a one-cell-wide grid.
export const GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT = 2 ** 21;
// Bounds the number of graph commands for unrolled physical timesteps.
export const GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT = 128;
export const GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH = 11;

// Bound float32 products in the transport, slope and exchange calculations.
export const SEDIMENT_MINIMUM_SPACING = Math.fround(1e-6);
export const SEDIMENT_MAXIMUM_SPACING = 1e8;
export const SEDIMENT_MAXIMUM_DEPTH = 1e8;
export const SEDIMENT_MAXIMUM_ELEVATION = 1e8;
export const SEDIMENT_MAXIMUM_VELOCITY = 1e5;
export const SEDIMENT_MAXIMUM_DISCHARGE = Math.fround(1e16);
// Face volumes are stored directly. Subnormal transfers can flush to zero on WebGPU.
export const SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME = 2 ** -126;
// A positive rainfall material thickness below the smallest normal float32 may flush to zero.
export const SEDIMENT_MINIMUM_RAIN_MATERIAL_THICKNESS = 2 ** -126;
// A subnormal water fraction can flush before multiplication by the donor's material.
export const SEDIMENT_MINIMUM_SOURCED_WATER_FRACTION = 2 ** -126;

export type GPUTerrainSedimentTransportSettings = {
  /** Default step duration in seconds. Defaults to 1. */
  timeStep?: number;
  /** Equilibrium suspended thickness per unit discharge, in s/m. Defaults to 0.01. */
  sedimentCapacity?: number;
  /** First-order erosion relaxation rate in s⁻¹. Defaults to 1. */
  erosionRate?: number;
  /** First-order deposition relaxation rate in s⁻¹. Defaults to 1. */
  depositionRate?: number;
  /** Absolute bed elevation change cap in meters per cell per step. Defaults to 0.01. */
  maximumBedChange?: number;
  /**
   * Depth in meters must exceed this threshold for nonzero capacity or source-free export.
   * Sourced advection uses any positive donor depth with accepted discharge. Defaults to 1e-5.
   */
  dryDepth?: number;
  /** Absolute tolerance in cubic meters for the material residual. Defaults to 1e-4. */
  massTolerance?: number;
};

export const SEDIMENT_CONTROLS = {
  timeStep: [4, 1, Math.fround(1e-6), 1e6],
  sedimentCapacity: [5, 0.01, 0, 1e6],
  erosionRate: [6, 1, 0, 1e6],
  depositionRate: [7, 1, 0, 1e6],
  maximumBedChange: [8, 0.01, 0, 1e6],
  dryDepth: [9, 1e-5, Math.fround(1e-8), SEDIMENT_MAXIMUM_DEPTH],
  massTolerance: [10, 1e-4, 0, Math.fround(1e20)]
} as const satisfies Record<keyof GPUTerrainSedimentTransportSettings, readonly number[]>;

export const SEDIMENT_MASS_FIELDS = [
  'initialMaterial',
  'storedMaterial',
  'outflow',
  'residual'
] as const;

export const SEDIMENT_EXTERNAL_MASS_FIELDS = ['rainIn', 'infiltrationLoss', 'bedExchange'] as const;
export const SEDIMENT_SOURCE_VIEW_FIELDS = [
  'rainfall',
  'infiltration',
  'rainfallConcentration',
  'depthRemainder'
] as const;

export function validateSedimentGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
): number {
  validateRequirement(id, Array.isArray(grid.affine), 'grid.affine must contain six finite values');
  const cellCount = validateRunoffGrid(id, grid, cellSizeMode);
  validateMaximumCount(
    id,
    'grid cell count',
    cellCount,
    GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT
  );
  const {cellSize, northEdge, southEdge} = getRasterGridGeoreference(grid);
  for (const [axis, size] of cellSize.entries()) {
    validateFiniteNumber(
      id,
      `grid.affine axis ${axis} spacing`,
      Math.fround(size),
      cellSizeMode === 'uniform' ? SEDIMENT_MINIMUM_SPACING : 2 ** -126,
      SEDIMENT_MAXIMUM_SPACING
    );
  }
  validateFiniteNumber(id, 'grid.affine first row edge', Math.fround(northEdge));
  validateFiniteNumber(id, 'grid.affine last row edge', Math.fround(southEdge));
  return cellCount;
}

/** Packs affine-derived geometry and numeric controls for a float32 GPUParameterBuffer. */
export function getGPUTerrainSedimentTransportParameterValues(
  settings: GPUTerrainSedimentTransportSettings,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): Float32Array {
  validateSedimentGrid(SEDIMENT_OPERATION, grid, cellSizeMode);
  const values = new Float32Array(GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH);
  writeRasterGridParameterValues(values, grid, {cellSizeIndex: 0, northEdgeIndex: 2});
  for (const name of Object.keys(SEDIMENT_CONTROLS) as (keyof typeof SEDIMENT_CONTROLS)[]) {
    const [slot, fallback, minimum, maximum] = SEDIMENT_CONTROLS[name];
    const value = settings[name] ?? fallback;
    validateFiniteNumber(SEDIMENT_OPERATION, name, value, minimum, maximum);
    values[slot] = value;
  }
  return values;
}
