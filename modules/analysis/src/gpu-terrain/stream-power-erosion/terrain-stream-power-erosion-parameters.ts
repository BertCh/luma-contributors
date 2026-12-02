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
import {
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';
import {writeRasterGridPrefix} from '../../raster-analysis/cost-distance/raster-grid-utils';

export const STREAM_POWER_OPERATION = 'GPUTerrainStreamPowerErosion';

/** Caps the eight float32 thermal edge volumes per cell at a 32 MiB binding. */
export const GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT = 1_048_576;

/** Caps the number of graph-declared level rounds in each of the forward and reverse sweeps. */
export const GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS = 512;

/** Four affine-derived words followed by seven numeric controls. */
export const GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH = 11;

// Bound float32 slopes, uplift, and the mass ledger even at maximum raster size.
export const STREAM_POWER_MINIMUM_SPACING = Math.fround(0.001);
export const STREAM_POWER_MAXIMUM_SPACING = 1e7;
export const STREAM_POWER_MAXIMUM_ELEVATION = 1e8;
export const STREAM_POWER_MINIMUM_AREA = Math.fround(1e-6);
export const STREAM_POWER_MAXIMUM_AREA = Math.fround(1e20);
// EPSG:3857 row-edge range, safely inside the ground-scale calculation's finite latitude range.
export const STREAM_POWER_MAXIMUM_MERCATOR_EDGE = 2.01e7;

export type GPUTerrainStreamPowerErosionSettings = {
  /** Duration of one fluvial timestep in caller time units. Defaults to 1. */
  timeStep?: number;
  /** Uniform vertical rate in meters per time unit, signed. Defaults to zero. */
  upliftRate?: number;
  /** K, in units consistent with meters, square meters and the timestep. Defaults to 1. */
  erodibility?: number;
  /** Area exponent m. Defaults to 0.5. */
  areaExponent?: number;
  /** Slope exponent n. Defaults to 1. */
  slopeExponent?: number;
  /** Talus angle in degrees. Defaults to 35. */
  talusAngle?: number;
  /** Fraction in [0, 1] controlling one thermal relaxation sweep. Defaults to zero. */
  thermalRelaxation?: number;
};

// Each control stores [slot, default, minimum, maximum].
export const STREAM_POWER_CONTROLS = {
  timeStep: [4, 1, 0, 1e6],
  upliftRate: [5, 0, -1e4, 1e4],
  erodibility: [6, 1, 0, 1e6],
  areaExponent: [7, 0.5, 0, 1],
  slopeExponent: [8, 1, 0.5, 4],
  talusAngle: [9, 35, 0, 89],
  thermalRelaxation: [10, 0, 0, 1]
} as const;

/** Packs the raster georeference and numeric controls for a float32 GPUParameterBuffer. */
export function getGPUTerrainStreamPowerErosionParameterValues(
  settings: GPUTerrainStreamPowerErosionSettings,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): Float32Array {
  validateStreamPowerGrid(STREAM_POWER_OPERATION, grid, cellSizeMode);
  const values = new Float32Array(GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH);
  writeRasterGridPrefix(values, grid);
  for (const name of Object.keys(STREAM_POWER_CONTROLS) as (keyof typeof STREAM_POWER_CONTROLS)[]) {
    const [slot, fallback, minimum, maximum] = STREAM_POWER_CONTROLS[name];
    const value = settings[name] ?? fallback;
    validateFiniteNumber(STREAM_POWER_OPERATION, name, value, minimum, maximum);
    values[slot] = value;
  }
  return values;
}

/** @internal */
export function validateStreamPowerGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
): number {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  validateRequirement(id, Array.isArray(grid.affine), 'grid.affine must contain six finite values');
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(
    id,
    'grid cell count',
    cellCount,
    1,
    GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT
  );
  validateRasterCellSizeMode(id, cellSizeMode);
  validateRasterGridOrthogonal(id, grid);
  validateRasterGridAxisAligned(id, grid, cellSizeMode);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'point' || grid.pixelInterpretation === 'area',
    'grid.pixelInterpretation must be area or point'
  );

  const {cellSize, northEdge, southEdge} = getRasterGridGeoreference(grid);
  const edgeLimit =
    cellSizeMode === 'geographic'
      ? 90
      : cellSizeMode === 'web-mercator'
        ? STREAM_POWER_MAXIMUM_MERCATOR_EDGE
        : Infinity;
  validateFiniteNumber(
    id,
    'grid.affine first row edge',
    Math.fround(northEdge),
    -edgeLimit,
    edgeLimit
  );
  validateFiniteNumber(
    id,
    'grid.affine last row edge',
    Math.fround(southEdge),
    -edgeLimit,
    edgeLimit
  );

  const georeference = {
    cellSize: [Math.fround(cellSize[0]), Math.fround(cellSize[1])] as const,
    northEdge: Math.fround(northEdge),
    southEdge: Math.fround(southEdge)
  };
  // Ground scale extrema lie at the sampled ends and near the equator. Including the
  // continuous equator bounds D8 midpoint distances as well as center cell areas.
  const rows = [0.5];
  if (cellSizeMode !== 'uniform') {
    rows.push(grid.height - 0.5);
    if (georeference.northEdge !== georeference.southEdge) {
      const equator =
        (grid.height * georeference.northEdge) / (georeference.northEdge - georeference.southEdge);
      rows.push(Math.max(0.5, Math.min(grid.height - 0.5, equator)));
    }
  }
  for (const row of rows) {
    const [columnSpacing, rowSpacing] = getRasterGroundCellSize(
      cellSizeMode,
      georeference,
      row,
      grid.height
    );
    validateFiniteNumber(
      id,
      'grid.affine ground column spacing',
      Math.fround(columnSpacing),
      STREAM_POWER_MINIMUM_SPACING,
      STREAM_POWER_MAXIMUM_SPACING
    );
    validateFiniteNumber(
      id,
      'grid.affine ground row spacing',
      Math.fround(rowSpacing),
      STREAM_POWER_MINIMUM_SPACING,
      STREAM_POWER_MAXIMUM_SPACING
    );
  }
  return cellCount;
}
