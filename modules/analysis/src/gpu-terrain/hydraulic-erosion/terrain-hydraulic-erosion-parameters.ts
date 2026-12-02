// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  getRasterGroundCellSize,
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {writeRasterGridPrefix} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';

export const EROSION_MASS_KEYS = [
  'initialMaterial',
  'storedMaterial',
  'outflow',
  'residual'
] as const;
// Ground distances keep diagonal squares, areas and reciprocal distances in a usable float32 range.
export const EROSION_MINIMUM_GROUND_SPACING = Math.fround(1e-6);
export const EROSION_MAXIMUM_GROUND_SPACING = 1e10;
// The affine prefix must allow the row-scale arithmetic to run before derived ground checks.
export const EROSION_MAXIMUM_AFFINE_SPACING = Math.fround(1e32);
export const EROSION_MAXIMUM_MERCATOR_EDGE = 250_000_000;

export const EROSION_OPERATION = 'GPUTerrainHydraulicErosion';
/** Caps the largest optional eight-direction scratch binding at 128 MiB. */
export const GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT = 2 ** 22;
/** Caps the number of unrolled passes per encoding. */
export const GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT = 128;

/** Fixed-step model controls. All lengths are in meters and times in seconds. */
export type GPUTerrainHydraulicErosionSettings = {
  /** Seconds per step. Defaults to 0.05. */
  timeStep?: number;
  /** Uniform added depth per second. Defaults to zero. */
  rainfallRate?: number;
  /** Virtual pipe cross-sectional area in m². Defaults to one. */
  pipeArea?: number;
  /** Sediment capacity coefficient Kc in seconds. Defaults to one. */
  sedimentCapacity?: number;
  /** Dissolution rate Ks in 1/s. Defaults to one. */
  dissolutionRate?: number;
  /** Deposition rate Kd in 1/s. Defaults to one. */
  depositionRate?: number;
  /** Fractional evaporation rate Ke in 1/s. Defaults to 0.01. */
  evaporationRate?: number;
  /** Depth at or below which no velocity is inferred. Defaults to 1e-5 m. */
  dryDepth?: number;
  /** Angle in degrees at which thermal transport begins. Defaults to 35. */
  talusAngle?: number;
  /** Thermal relaxation rate in 1/s. Defaults to one. */
  thermalRate?: number;
  /** Absolute allowable material closure residual in m³. Defaults to 0.001. */
  massTolerance?: number;
};

// Bound the explicit step and coefficients, keep denominators normal in float32, and stay away
// from the tangent singularity. These are input bounds, not a stability guarantee.
export const EROSION_SETTINGS = {
  // Entries are [parameter slot, default value, minimum, maximum].
  timeStep: [4, 0.05, Math.fround(1e-6), 60],
  rainfallRate: [5, 0, 0, 10],
  pipeArea: [6, 1, 0, 1e6],
  sedimentCapacity: [7, 1, 0, 1e3],
  dissolutionRate: [8, 1, 0, 1e3],
  depositionRate: [9, 1, 0, 1e3],
  evaporationRate: [10, 0.01, 0, 1e3],
  dryDepth: [11, 1e-5, Math.fround(1e-8), 1],
  talusAngle: [12, 35, 0, 89],
  thermalRate: [13, 1, 0, 1e3],
  massTolerance: [14, 0.001, 0, Infinity]
} as const;

export const GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH = 15;

/** Packs the affine-derived grid prefix and model controls for a float32 GPUParameterBuffer. */
export function getGPUTerrainHydraulicErosionParameterValues(
  settings: GPUTerrainHydraulicErosionSettings,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): Float32Array {
  validateErosionGrid(EROSION_OPERATION, grid, cellSizeMode);
  const values = new Float32Array(GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH);
  writeRasterGridPrefix(values, grid);
  for (const key of Object.keys(EROSION_SETTINGS) as (keyof typeof EROSION_SETTINGS)[]) {
    const [slot, fallback, minimum, maximum] = EROSION_SETTINGS[key];
    const value = settings[key] ?? fallback;
    validateFiniteNumber(EROSION_OPERATION, key, value, minimum, maximum);
    values[slot] = value;
  }
  return values;
}

export function validateErosionGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
): number {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  validateRequirement(id, grid.affine != null, 'grid affine must be six finite values');
  const maximum = GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT;
  validateCapacity(id, 'grid.width', grid.width, 1, maximum);
  validateCapacity(id, 'grid.height', grid.height, 1, maximum);
  validateCapacity(id, 'grid cell count', grid.width * grid.height, 1, maximum);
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
  if (cellSizeMode === 'geographic') {
    validateRequirement(
      id,
      Math.abs(northEdge) <= 90 && Math.abs(southEdge) <= 90,
      'grid.affine geographic row edges must lie in [-90, 90] degrees'
    );
  } else if (cellSizeMode === 'web-mercator') {
    validateFiniteNumber(
      id,
      'grid.affine first row edge',
      northEdge,
      -EROSION_MAXIMUM_MERCATOR_EDGE,
      EROSION_MAXIMUM_MERCATOR_EDGE
    );
    validateFiniteNumber(
      id,
      'grid.affine last row edge',
      southEdge,
      -EROSION_MAXIMUM_MERCATOR_EDGE,
      EROSION_MAXIMUM_MERCATOR_EDGE
    );
  }
  const packed = {
    cellSize: [Math.fround(cellSize[0]), Math.fround(cellSize[1])] as const,
    northEdge: Math.fround(northEdge),
    southEdge: Math.fround(southEdge)
  };
  // The WGS84 scale factors used by both modes are monotone in absolute latitude. The first
  // and last centers cover the farthest latitude. Check the center nearest the equator as well.
  const rows = [0.5];
  if (cellSizeMode !== 'uniform') {
    validateFiniteNumber(
      id,
      'grid.affine column coefficient',
      packed.cellSize[0],
      0,
      EROSION_MAXIMUM_AFFINE_SPACING
    );
    validateFiniteNumber(
      id,
      'grid.affine row coefficient',
      packed.cellSize[1],
      0,
      EROSION_MAXIMUM_AFFINE_SPACING
    );
    rows.push(grid.height - 0.5);
    if (packed.northEdge !== packed.southEdge) {
      const equator = (grid.height * packed.northEdge) / (packed.northEdge - packed.southEdge);
      rows.push(Math.max(0, Math.min(grid.height - 1, Math.floor(equator))) + 0.5);
    }
  }
  for (const row of rows) {
    const [columnSpacing, rowSpacing] = getRasterGroundCellSize(
      cellSizeMode,
      packed,
      row,
      grid.height
    );
    if (cellSizeMode === 'geographic') {
      const latitude = Math.fround(
        packed.northEdge + (packed.southEdge - packed.northEdge) * (row / grid.height)
      );
      validateRequirement(
        id,
        Math.abs(latitude) < 90,
        'grid.affine geographic column spacing must be positive at rounded row centers'
      );
    }
    validateFiniteNumber(
      id,
      'grid.affine column spacing',
      columnSpacing,
      EROSION_MINIMUM_GROUND_SPACING,
      EROSION_MAXIMUM_GROUND_SPACING
    );
    validateFiniteNumber(
      id,
      'grid.affine row spacing',
      rowSpacing,
      EROSION_MINIMUM_GROUND_SPACING,
      EROSION_MAXIMUM_GROUND_SPACING
    );
  }
  return cellCount;
}
