// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUSpatialContext,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateRasterGrid, validateRasterGridOrthogonal} from '../raster-band-utils';
import {validateReactionDiffusionGridUnits} from './reaction-diffusion-grid';

/** The two-word state at this cap consumes one WebGPU baseline 128 MiB storage binding. */
export const GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT = 2 ** 24;
/** Each step contributes one raster dispatch and one commit dispatch to the command graph. */
export const GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT = 2048;
/** Time step, two diffusion coefficients, feed, kill, and two inverse squared axis spacings. */
export const GPU_REACTION_DIFFUSION_PARAMETER_LENGTH = 7;
/** Leaves float32 headroom for the discrete update while covering normal model concentrations. */
export const GPU_REACTION_DIFFUSION_MAXIMUM_CONCENTRATION = 2 ** 120;

/** A normalized-coefficient Euler step uses time steps no greater than one. */
const MAXIMUM_TIME_STEP = 1;
/** Each normalized rate is finite and at most one per model time unit. */
export const REACTION_DIFFUSION_MAXIMUM_RATE = 1;
/** Smallest normal float32; time and inverse squared spacing may be flushed otherwise. */
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export const REACTION_DIFFUSION_PARAMETER_SLOTS = {
  timeStep: 0,
  diffusionU: 1,
  diffusionV: 2,
  feed: 3,
  kill: 4,
  inverseColumnSpacingSquared: 5,
  inverseRowSpacingSquared: 6
} as const;

const CONTRIBUTOR_ID = 'reaction-diffusion';

export type GPUReactionDiffusionSettings = {
  timeStep: number;
  diffusionU: number;
  diffusionV: number;
  /** Scalar feed rate. Defaults to 0.02. */
  feed?: number;
  /** Scalar kill rate. Defaults to 0.059. */
  kill?: number;
};

/**
 * Creates the float32 packet for a caller-owned GPUParameterBuffer.
 * Supply the frame's orthogonal raster grid to pack metrics from its affine. Omit it for unit cells.
 * If the contributor declares a spatial context, pass the same context when packing frame metrics.
 * Referenced grids must establish a common linear unit for both horizontal axes.
 */
export function getGPUReactionDiffusionParameterValues(
  settings: GPUReactionDiffusionSettings,
  grid?: GPURasterMetadata,
  spatialContext?: GPUSpatialContext
): Float32Array {
  const {timeStep, diffusionU, diffusionV, feed = 0.02, kill = 0.059} = settings;
  validateFiniteNumber(
    CONTRIBUTOR_ID,
    'timeStep',
    timeStep,
    MINIMUM_NORMAL_FLOAT32,
    MAXIMUM_TIME_STEP
  );
  validateFiniteNumber(CONTRIBUTOR_ID, 'diffusionU', diffusionU, 0);
  validateFiniteNumber(CONTRIBUTOR_ID, 'diffusionV', diffusionV, 0);
  validateFiniteNumber(CONTRIBUTOR_ID, 'feed', feed, 0, REACTION_DIFFUSION_MAXIMUM_RATE);
  validateFiniteNumber(CONTRIBUTOR_ID, 'kill', kill, 0, REACTION_DIFFUSION_MAXIMUM_RATE);
  if (grid) validateRasterGrid(CONTRIBUTOR_ID, grid);
  const [inverseColumnSpacingSquared, inverseRowSpacingSquared] = getReactionDiffusionAxisMetrics(
    CONTRIBUTOR_ID,
    grid,
    spatialContext
  );
  return new Float32Array([
    timeStep,
    diffusionU,
    diffusionV,
    feed,
    kill,
    inverseColumnSpacingSquared,
    inverseRowSpacingSquared
  ]);
}

export function getReactionDiffusionPlan(
  id: string,
  maximumTimeStep: number,
  maximumDiffusivity: number,
  grid: GPURasterMetadata,
  spatialContext?: GPUSpatialContext
) {
  validateFiniteNumber(
    id,
    'maximumTimeStep',
    maximumTimeStep,
    MINIMUM_NORMAL_FLOAT32,
    MAXIMUM_TIME_STEP
  );
  validateFiniteNumber(id, 'maximumDiffusivity', maximumDiffusivity, 0);
  const [maximumInverseColumnSpacingSquared, maximumInverseRowSpacingSquared] =
    getReactionDiffusionAxisMetrics(id, grid, spatialContext);
  const timeStep = Math.fround(maximumTimeStep);
  const diffusivity = Math.fround(maximumDiffusivity);
  const columnWeight = timeStep * diffusivity * maximumInverseColumnSpacingSquared;
  const rowWeight = timeStep * diffusivity * maximumInverseRowSpacingSquared;
  validateRequirement(
    id,
    columnWeight + rowWeight <= 0.5 && Math.fround(columnWeight) + Math.fround(rowWeight) <= 0.5,
    'maximumTimeStep and maximumDiffusivity must satisfy the explicit diffusion limit dt · D · (1/columnSpacing² + 1/rowSpacing²) ≤ 0.5'
  );
  return {
    timeStep,
    diffusivity,
    maximumInverseColumnSpacingSquared,
    maximumInverseRowSpacingSquared
  };
}

function getReactionDiffusionAxisMetrics(
  id: string,
  grid: GPURasterMetadata | undefined,
  spatialContext?: GPUSpatialContext
): readonly [number, number] {
  validateReactionDiffusionGridUnits(id, grid?.coordinateReferenceSystem, spatialContext);
  if (!grid) return [1, 1];
  validateRasterGridOrthogonal(id, grid);
  const [columnEast, rowEast, , columnNorth, rowNorth] = grid.affine;
  const inverseColumnSpacingSquared = Math.fround(1 / Math.hypot(columnEast, columnNorth) ** 2);
  const inverseRowSpacingSquared = Math.fround(1 / Math.hypot(rowEast, rowNorth) ** 2);
  validateFiniteNumber(
    id,
    'grid.affine inverse squared column spacing',
    inverseColumnSpacingSquared,
    MINIMUM_NORMAL_FLOAT32
  );
  validateFiniteNumber(
    id,
    'grid.affine inverse squared row spacing',
    inverseRowSpacingSquared,
    MINIMUM_NORMAL_FLOAT32
  );
  return [inverseColumnSpacingSquared, inverseRowSpacingSquared];
}

/** A disk centered at an integer raster cell, in pixel units. */
export type GPUReactionDiffusionSeed = {
  column: number;
  row: number;
  radius: number;
};

/**
 * Builds an interleaved Float32Array for the primary state buffer. Cells in the union of the
 * seed disks are (U,V) = (0.5,0.25); the background is (1,0). Disks clip to the grid edges.
 * Seed positions specify the perturbation directly and give reproducible results.
 */
export function createGPUReactionDiffusionInitialState(
  width: number,
  height: number,
  seeds: readonly GPUReactionDiffusionSeed[] = []
): Float32Array {
  validateCapacity(CONTRIBUTOR_ID, 'width', width, 1, GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT);
  validateCapacity(CONTRIBUTOR_ID, 'height', height, 1, GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT);
  validateCapacity(
    CONTRIBUTOR_ID,
    'width × height',
    width * height,
    1,
    GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT
  );
  const maximumRadius = Math.ceil(Math.hypot(width - 1, height - 1));
  for (const seed of seeds) {
    validateCapacity(CONTRIBUTOR_ID, 'seed.column', seed.column, 0, width - 1);
    validateCapacity(CONTRIBUTOR_ID, 'seed.row', seed.row, 0, height - 1);
    validateCapacity(CONTRIBUTOR_ID, 'seed.radius', seed.radius, 0, maximumRadius);
  }

  const state = new Float32Array(2 * width * height);
  for (let component = 0; component < state.length; component += 2) {
    state[component] = 1;
  }
  for (const {column, row, radius} of seeds) {
    const lastRow = Math.min(height - 1, row + radius);
    const lastColumn = Math.min(width - 1, column + radius);
    for (let rasterRow = Math.max(0, row - radius); rasterRow <= lastRow; rasterRow++) {
      for (
        let rasterColumn = Math.max(0, column - radius);
        rasterColumn <= lastColumn;
        rasterColumn++
      ) {
        if ((rasterColumn - column) ** 2 + (rasterRow - row) ** 2 <= radius ** 2) {
          const component = 2 * (rasterRow * width + rasterColumn);
          state[component] = 0.5;
          state[component + 1] = 0.25;
        }
      }
    }
  }
  return state;
}
