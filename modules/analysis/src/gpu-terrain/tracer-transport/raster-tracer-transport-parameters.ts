// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPURasterCellSizeMode,
  writeRasterGridParameterValues
} from '../../analysis-core/contracts/raster-grid';
import {
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRunoffGrid} from '../surface-runoff/terrain-surface-runoff-parameters';

export const TRACER_TRANSPORT_OPERATION = 'GPURasterTracerTransport';

// Eight float32 ledger planes fit in one 128 MiB storage binding at this size.
export const GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT = 2 ** 22;
// Each substep adds two command nodes. This limits unrolled graph and encoding costs.
export const GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS = 256;
// Leaves room for float32 rounding in the combined advective and diffusive CFL test.
export const GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT = 0.98;
export const GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH = 12;

export const TRACER_MAXIMUM_FLOAT32 = Math.fround(3.4028234663852886e38);
export const TRACER_MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPURasterTracerTransportSettings = {
  /** Requested duration in seconds. Defaults to 1. */
  timeStep?: number;
  /** Horizontal diffusivity in m²/s. Defaults to 0. */
  diffusivity?: number;
  /** First-order decay rate in s⁻¹. Defaults to 0. */
  decayRate?: number;
  /** Settling velocity in m/s. Defaults to 0. */
  settlingVelocity?: number;
  /** A cell is wet only above this water depth in meters. Defaults to 1e-5. */
  dryDepth?: number;
  /** Upper concentration for flux evaluation and bound diagnostics. Defaults to the float32 maximum. */
  maximumConcentration?: number;
  /** Absolute concentration tolerance for bound diagnostics. Defaults to 1e-5. */
  boundTolerance?: number;
  /** Optional prescribed concentration on open inflow. Defaults to using interior concentration. */
  inflowConcentration?: number;
};

export const TRACER_PARAMETER_SLOT = {
  timeStep: 4,
  diffusivity: 5,
  decayRate: 6,
  settlingVelocity: 7,
  dryDepth: 8,
  maximumConcentration: 9,
  boundTolerance: 10,
  inflowConcentration: 11
} as const;

export function validateTracerTransportGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
): number {
  validateRequirement(
    id,
    grid != null && Array.isArray(grid.affine),
    'grid must supply raster metadata with a six-element affine'
  );
  const cellCount = validateRunoffGrid(id, grid, cellSizeMode);
  validateMaximumCount(
    id,
    'grid cell count',
    cellCount,
    GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT
  );
  return cellCount;
}

/** Packs raster geometry and controls for a float32 GPUParameterBuffer. */
export function getGPURasterTracerTransportParameterValues(
  settings: GPURasterTracerTransportSettings,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): Float32Array {
  const id = TRACER_TRANSPORT_OPERATION;
  validateTracerTransportGrid(id, grid, cellSizeMode);
  const {
    timeStep = 1,
    diffusivity = 0,
    decayRate = 0,
    settlingVelocity = 0,
    dryDepth = 1e-5,
    maximumConcentration = TRACER_MAXIMUM_FLOAT32,
    boundTolerance = 1e-5,
    inflowConcentration
  } = settings;
  const values = new Float32Array(GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH);
  writeRasterGridParameterValues(values, grid, {cellSizeIndex: 0, northEdgeIndex: 2});
  validateFiniteNumber(id, 'timeStep', timeStep, TRACER_MINIMUM_NORMAL_FLOAT32);
  for (const [name, value] of Object.entries({
    diffusivity,
    decayRate,
    settlingVelocity,
    dryDepth,
    maximumConcentration,
    boundTolerance,
    inflowConcentration
  })) {
    if (value !== undefined) validateFiniteNumber(id, name, value, 0);
  }
  values.set(
    [
      timeStep,
      diffusivity,
      decayRate,
      settlingVelocity,
      dryDepth,
      maximumConcentration,
      boundTolerance,
      inflowConcentration ?? -1
    ],
    TRACER_PARAMETER_SLOT.timeStep
  );
  return values;
}

export const TRACER_MASS_BALANCE_FIELDS = [
  'initialMass',
  'totalMass',
  'inflow',
  'outflow',
  'reactionLoss',
  'residual'
] as const;
