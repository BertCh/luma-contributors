// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  MAXIMUM_TRANSFORM_SIDE,
  MINIMUM_TRANSFORM_SIDE
} from '../../analysis-core/kernels/analysis-spectral-limits';
import {
  validateFiniteNumber,
  validatePowerOfTwo,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-analysis/raster-band-utils';

export const GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH = 8;
export const FLOW_CARTOGRAM_ID = 'flow-cartogram';
// Even reflection doubles both axes of the published radix-2 transform.
export const MINIMUM_FLOW_CARTOGRAM_GRID_SIDE = MINIMUM_TRANSFORM_SIDE;
export const MAXIMUM_FLOW_CARTOGRAM_GRID_SIDE = MAXIMUM_TRANSFORM_SIDE / 2;
// Keep a relative density floor away from zero before division in the velocity field.
export const MINIMUM_FLOW_CARTOGRAM_RELATIVE_DENSITY = 1 / 1024;
// Keep coordinates in a useful float32 range relative to cell sizes, with bounded aspect ratio.
export const MINIMUM_FLOW_CARTOGRAM_CELL_SIZE = Math.fround(1e-12);
export const MAXIMUM_FLOW_CARTOGRAM_CELL_SIZE = Math.fround(1e12);
export const MAXIMUM_FLOW_CARTOGRAM_ASPECT_RATIO = 16;
export const MAXIMUM_FLOW_CARTOGRAM_ORIGIN_CELLS = 2 ** 20;

export type GPUFlowCartogramParameters = {
  /** Maximum acceptable relative area error per feature, from 0 to 0.5. Default 0.05. */
  areaErrorTolerance?: number;
  /** Floor relative to the mean source density, from 1/1024 to 1. Default 0.05. */
  minimumDensity?: number;
  /** Initial blend with a separable three-tap binomial blur, from 0 to 1. Halved per correction. Default 0. */
  smoothing?: number;
  /** Upper time step in the unit-time flow, from 1/256 to 1/4. Default 1/8. */
  maximumTimeStep?: number;
};

export function validateFlowCartogramGrid(id: string, grid: GPURasterMetadata): void {
  for (const axis of ['width', 'height'] as const) {
    validatePowerOfTwo(
      id,
      `grid.${axis}`,
      grid[axis],
      MINIMUM_FLOW_CARTOGRAM_GRID_SIDE,
      MAXIMUM_FLOW_CARTOGRAM_GRID_SIDE
    );
  }
  const [stepX, shearX, originX, shearY, stepY, originY] = grid.affine;
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  validateRequirement(
    id,
    grid.affine.length === 6 && shearX === 0 && shearY === 0,
    'grid.affine must contain six axis-aligned coefficients with both shears zero'
  );
  validateFiniteNumber(
    id,
    'grid.affine column step',
    stepX,
    MINIMUM_FLOW_CARTOGRAM_CELL_SIZE,
    MAXIMUM_FLOW_CARTOGRAM_CELL_SIZE
  );
  validateFiniteNumber(
    id,
    'grid.affine absolute row step',
    Math.abs(stepY),
    MINIMUM_FLOW_CARTOGRAM_CELL_SIZE,
    MAXIMUM_FLOW_CARTOGRAM_CELL_SIZE
  );
  const aspectRatio = Math.max(stepX, Math.abs(stepY)) / Math.min(stepX, Math.abs(stepY));
  validateFiniteNumber(
    id,
    'grid.affine cell aspect ratio',
    aspectRatio,
    1,
    MAXIMUM_FLOW_CARTOGRAM_ASPECT_RATIO
  );
  const shift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  for (const [name, origin, step] of [
    ['column', originX, stepX],
    ['row', originY, stepY]
  ] as const) {
    validateFiniteNumber(
      id,
      `grid.affine ${name} corner origin in cells`,
      origin / step + shift,
      -MAXIMUM_FLOW_CARTOGRAM_ORIGIN_CELLS,
      MAXIMUM_FLOW_CARTOGRAM_ORIGIN_CELLS
    );
  }
}

/**
 * Packs the frame's raster placement and flow controls for a float32 GPUParameterBuffer.
 * The grid dimensions must match the contributor's. The first four words are the world-space
 * corner of stored cell (0, 0) and the signed world step along each axis.
 */
export function getGPUFlowCartogramParameterValues(
  grid: GPURasterMetadata,
  options: GPUFlowCartogramParameters = {},
  target = new Float32Array(GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUFlowCartogramParameterValues';
  validateFlowCartogramGrid(id, grid);
  validateParameterTarget(id, target, GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH);
  const {
    areaErrorTolerance = 0.05,
    minimumDensity = 0.05,
    smoothing = 0,
    maximumTimeStep = 0.125
  } = options;
  validateFiniteNumber(id, 'areaErrorTolerance', areaErrorTolerance, 0, 0.5);
  validateFiniteNumber(
    id,
    'minimumDensity',
    minimumDensity,
    MINIMUM_FLOW_CARTOGRAM_RELATIVE_DENSITY,
    1
  );
  validateFiniteNumber(id, 'smoothing', smoothing, 0, 1);
  validateFiniteNumber(id, 'maximumTimeStep', maximumTimeStep, 1 / 256, 1 / 4);

  const [stepX, , originX, , stepY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  target.set([
    originX + shift * stepX,
    originY + shift * stepY,
    stepX,
    stepY,
    areaErrorTolerance,
    minimumDensity,
    smoothing,
    maximumTimeStep
  ]);
  return target;
}
