// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Explicit FTCS stability bound for a square raster with four faces per cell. */
export const GPU_RASTER_DIFFUSION_EXPLICIT_MAXIMUM_COURANT = 0.25;
/** Retains the unit diagonal term of backward Euler in float32 even with four full faces. */
export const GPU_RASTER_DIFFUSION_IMPLICIT_MAXIMUM_COURANT = 65536;
/** Caps the number of time steps declared by one graph contribution. */
export const GPU_RASTER_DIFFUSION_MAXIMUM_STEP_COUNT = 1024;
/** Caps Jacobi updates for one backward-Euler time step. */
export const GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS = 512;
/** Keeps four-face packed indexing in uint32; device binding limits normally bind first. */
export const GPU_RASTER_DIFFUSION_MAXIMUM_CELL_COUNT = 0x3fffffff;

/** Smallest positive normal float32; time and area must survive subnormal flushing. @internal */
export const DIFFUSION_MINIMUM_POSITIVE_VALUE = 2 ** -126;
/** Six per-encoding float32 values, in the order returned by the packer. */
export const GPU_RASTER_DIFFUSION_PARAMETER_LENGTH = 6;

/** Numeric controls written by the caller into a GPUParameterBuffer before encoding. */
export type GPURasterDiffusionParameterOptions = {
  /** Per-step time increment, in the time units of the diffusivity and source rate. */
  timeStep: number;
  /** Scalar diffusivity when no band is supplied. Defaults to zero; ignored with a band. */
  uniformDiffusivity?: number;
  /** Value imposed on valid outermost raster cells for Dirichlet boundaries. Defaults to zero. */
  dirichletValue?: number;
  /** Absolute infinity-norm tolerance on the diagonally scaled backward-Euler residual. Defaults to 1e-6. */
  solverTolerance?: number;
  /** Neumann relative mass tolerance, with a unit floor on the reference mass. Defaults to 1e-5. */
  massTolerance?: number;
  /** Raster metadata for this submission. Omission uses the construction grid's affine. */
  grid?: GPURasterMetadata;
};

/** Packs time step, scalar diffusivity, Dirichlet value, solver tolerance, mass tolerance and cell size. */
export function getGPURasterDiffusionParameterValues(
  options: GPURasterDiffusionParameterOptions
): Float32Array {
  const id = 'raster-diffusion';
  const {
    timeStep,
    uniformDiffusivity = 0,
    dirichletValue = 0,
    solverTolerance = 1e-6,
    massTolerance = 1e-5,
    grid
  } = options;
  validateDiffusionTimeStep(id, 'timeStep', timeStep);
  validateFiniteNumber(id, 'uniformDiffusivity', uniformDiffusivity, 0);
  validateFiniteNumber(id, 'dirichletValue', dirichletValue);
  validateFiniteNumber(id, 'solverTolerance', solverTolerance, 0);
  validateFiniteNumber(id, 'massTolerance', massTolerance, 0, 1);
  let packedCellSize = 0;
  if (grid !== undefined) {
    packedCellSize = Math.fround(getDiffusionCellSize(id, grid.affine));
    validateFiniteNumber(
      id,
      'grid.affine cell area',
      packedCellSize ** 2,
      DIFFUSION_MINIMUM_POSITIVE_VALUE
    );
  }
  return Float32Array.of(
    timeStep,
    uniformDiffusivity,
    dirichletValue,
    solverTolerance,
    massTolerance,
    packedCellSize
  );
}

/** Validates a square planar affine and returns its unsigned spacing. @internal */
export function getDiffusionCellSize(id: string, affine: GPURasterMetadata['affine']): number {
  validateRequirement(
    id,
    Array.isArray(affine) && affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must be six finite values'
  );
  const [columnStep, columnSkew, , rowSkew, rowStep] = affine;
  validateRequirement(
    id,
    columnSkew === 0 &&
      rowSkew === 0 &&
      columnStep !== 0 &&
      Math.abs(columnStep) === Math.abs(rowStep),
    'grid.affine must describe an axis-aligned square grid with nonzero cell size'
  );
  return Math.abs(columnStep);
}

/** Checks the host and float32 ranges of a time step. @internal */
export function validateDiffusionTimeStep(id: string, name: string, value: number): void {
  validateFiniteNumber(id, name, value, DIFFUSION_MINIMUM_POSITIVE_VALUE);
}

/** Validates the construction bounds and returns the minimum spacing in shader precision. @internal */
export function validateDiffusionEnvelope(
  id: string,
  maximumTimeStep: number,
  maximumDiffusivity: number,
  cellSize: number,
  method: 'explicit' | 'implicit-jacobi'
): number {
  validateDiffusionTimeStep(id, 'maximumTimeStep', maximumTimeStep);
  validateFiniteNumber(id, 'maximumDiffusivity', maximumDiffusivity, 0);
  validateRequirement(
    id,
    maximumDiffusivity === 0 || maximumDiffusivity >= DIFFUSION_MINIMUM_POSITIVE_VALUE,
    'maximumDiffusivity must be zero or a positive normal float32'
  );
  const area = cellSize * cellSize;
  validateFiniteNumber(id, 'grid.affine cell area', area, DIFFUSION_MINIMUM_POSITIVE_VALUE);
  const minimumCellSize = Math.fround(cellSize);
  const packedArea = minimumCellSize ** 2;
  validateFiniteNumber(id, 'grid.affine cell area', packedArea, DIFFUSION_MINIMUM_POSITIVE_VALUE);
  const maximumCourant =
    (Math.fround(maximumTimeStep) * Math.fround(maximumDiffusivity)) / packedArea;
  const limit =
    method === 'explicit'
      ? GPU_RASTER_DIFFUSION_EXPLICIT_MAXIMUM_COURANT
      : GPU_RASTER_DIFFUSION_IMPLICIT_MAXIMUM_COURANT;
  validateRequirement(
    id,
    (maximumTimeStep * maximumDiffusivity) / area <= limit && maximumCourant <= limit,
    `maximumTimeStep * maximumDiffusivity / cellSize^2 must be <= ${limit} for ${method}`
  );
  return minimumCellSize;
}
