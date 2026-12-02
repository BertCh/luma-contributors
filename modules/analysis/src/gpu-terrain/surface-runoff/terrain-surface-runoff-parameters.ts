// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterGridGeoreference,
  validateRasterCellSizeMode,
  writeRasterGridParameterValues,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';

/** Caps scratch and keeps cell and face indexing within the exact Float32 integer range per axis. */
export const GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT = 2 ** 24;
/** Keeps the cost of declaring and encoding a single unrolled graph bounded. */
export const GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT = 256;
export const GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH = 10;

/** Inputs for a parameter record; units are meters and seconds. */
export type GPUTerrainSurfaceRunoffSettings = {
  /** Fixed step or upper bound on an adaptive step, in seconds. Defaults to 1. */
  timeStep?: number;
  /** Safety factor for the two-axis CFL bound, in (0, 1]. Defaults to 0.5. */
  courantFactor?: number;
  /** Scalar precipitation rate in m/s. Defaults to 0. */
  rainfallRate?: number;
  /** Scalar Manning coefficient in s/m^(1/3). Defaults to 0.03. Zero disables drag. */
  manningRoughness?: number;
  /** Scalar infiltration capacity in m/s. Defaults to 0. */
  infiltrationRate?: number;
  /** Depth at or below which a face does not carry flow, in meters. Defaults to 1e-5. */
  dryDepth?: number;
};

export const RUNOFF_PARAMETER_SLOT = {
  rainfallRate: 4,
  manningRoughness: 5,
  infiltrationRate: 6,
  timeStep: 7,
  courantFactor: 8,
  dryDepth: 9
} as const;

export const RUNOFF_GRAVITY = 9.81;

/** Returns the total number of staggered faces, including perimeter faces. */
export function getGPUTerrainSurfaceRunoffFaceCount(width: number, height: number): number {
  validateRunoffDimensions('GPUTerrainSurfaceRunoff', width, height);
  return (width + 1) * height + width * (height + 1);
}

/** Packs the grid spacing and scalar settings for a float32 GPUParameterBuffer. */
export function getGPUTerrainSurfaceRunoffParameterValues(
  settings: GPUTerrainSurfaceRunoffSettings,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): Float32Array {
  const id = 'GPUTerrainSurfaceRunoff';
  validateRunoffGrid(id, grid, cellSizeMode);
  const values = new Float32Array(GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH);
  writeRasterGridParameterValues(values, grid, {cellSizeIndex: 0, northEdgeIndex: 2});
  const {
    rainfallRate = 0,
    manningRoughness = 0.03,
    infiltrationRate = 0,
    timeStep = 1,
    courantFactor = 0.5,
    dryDepth = 1e-5
  } = settings;
  const scalars = {
    rainfallRate,
    manningRoughness,
    infiltrationRate,
    timeStep,
    courantFactor,
    dryDepth
  };
  for (const [name, slot] of Object.entries(RUNOFF_PARAMETER_SLOT)) {
    const key = name as keyof typeof scalars;
    validateFiniteNumber(id, key, scalars[key], 0, key === 'courantFactor' ? 1 : Infinity);
    values[slot] = scalars[key];
  }
  validateRequirement(
    id,
    values[RUNOFF_PARAMETER_SLOT.timeStep] > 0,
    'timeStep must be positive in float32'
  );
  validateRequirement(
    id,
    values[RUNOFF_PARAMETER_SLOT.courantFactor] > 0,
    'courantFactor must be positive in float32'
  );
  return values;
}

export function validateRunoffGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
): number {
  validateRunoffDimensions(id, grid.width, grid.height);
  const cellCount = validateRasterGrid(id, grid);
  validateRasterCellSizeMode(id, cellSizeMode);
  validateRasterGridOrthogonal(id, grid);
  validateRasterGridAxisAligned(id, grid, cellSizeMode);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const {cellSize, northEdge, southEdge} = getRasterGridGeoreference(grid);
  validateFiniteNumber(id, 'grid.affine first row edge', northEdge);
  validateFiniteNumber(id, 'grid.affine last row edge', southEdge);
  const area = Math.fround(cellSize[0] * cellSize[1]);
  if (cellSizeMode === 'uniform') {
    validateRequirement(
      id,
      area > 0 && Number.isFinite(area),
      'grid.affine cell area must be positive and finite in float32'
    );
  }
  if (cellSizeMode === 'geographic') {
    validateRequirement(
      id,
      Math.abs(northEdge) <= 90 && Math.abs(southEdge) <= 90,
      'grid.affine geographic row edges must lie in [-90, 90] degrees'
    );
  }
  return cellCount;
}

function validateRunoffDimensions(id: string, width: number, height: number): void {
  validateCapacity(id, 'grid.width', width, 1, GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'grid.height', height, 1, GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT);
  validateCapacity(
    id,
    'grid cell count',
    width * height,
    1,
    GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT
  );
}
