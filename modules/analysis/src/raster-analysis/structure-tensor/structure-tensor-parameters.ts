// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Four inverse-transpose coefficients, Harris k, and the corner response threshold. */
export const GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH = 6;
/** Bounds the separable smoothing passes to 65 taps along each axis. */
export const MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA = 8;
/** Bounds the non-maximum suppression window to 17 x 17 cells. */
export const MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS = 8;
/** Keeps each stencil's two-dimensional dispatch portable and row-major indices within uint32. */
export const MAXIMUM_STRUCTURE_TENSOR_GRID_AXIS = 65535;
/** The four words per cell in tensor scratch must be addressable by uint32. */
export const MAXIMUM_STRUCTURE_TENSOR_CELL_COUNT = 2 ** 30;

/** Per-frame settings for the dense Harris output and optional compact corner list. */
export type GPURasterStructureTensorSettings = {
  /** Harris penalty in [0, 1]. Defaults to 0.05. */
  harrisK?: number;
  /** Exclusive lower bound in the selected response's units. Defaults to 0. */
  minimumResponse?: number;
};

/** @internal Computes J^-T for the affine's column and row derivatives. */
export function getStructureTensorGradientTransform(id: string, grid: GPURasterMetadata) {
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite, nonzero determinant'
  );
  const transform = [rowY, -columnY, -rowX, columnX].map(coefficient =>
    Math.fround(coefficient / determinant)
  );
  const [first, second, third, fourth] = transform;
  validateRequirement(
    id,
    transform.every(Number.isFinite) && first * fourth - second * third !== 0,
    'grid.affine inverse transpose must remain finite and nonsingular in float32'
  );
  return transform;
}

/**
 * Packs [matrix00, matrix01, matrix10, matrix11, harrisK, minimumResponse].
 * The matrix transforms [column derivative, row derivative] into [world x derivative,
 * world y derivative].
 * Supply the input raster's grid, then write these values to a GPUParameterBuffer.
 * The graph checks the four encoded basis coefficients together on each submission.
 */
export function getGPURasterStructureTensorParameterValues(
  settings: GPURasterStructureTensorSettings,
  grid: GPURasterMetadata,
  target = new Float32Array(GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH)
): Float32Array {
  const id = 'GPURasterStructureTensor';
  const harrisK = settings.harrisK ?? 0.05;
  const minimumResponse = settings.minimumResponse ?? 0;
  validateParameterTarget(id, target, GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH);
  validateFiniteNumber(id, 'harrisK', harrisK, 0, 1);
  validateFiniteNumber(id, 'minimumResponse', minimumResponse);
  target.set(getStructureTensorGradientTransform(id, grid));
  target[4] = harrisK;
  target[5] = minimumResponse;
  return target;
}

/** @internal Validates the shared shape before either graph form declares its ports. */
export function getStructureTensorCellCount(id: string, grid: GPURasterMetadata): number {
  validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_STRUCTURE_TENSOR_GRID_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_STRUCTURE_TENSOR_GRID_AXIS);
  const cellCount = grid.width * grid.height;
  validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_STRUCTURE_TENSOR_CELL_COUNT);
  return cellCount;
}

/** @internal Nonnegative offsets of the normalized, symmetric 1D Gaussian. */
export function getStructureTensorGaussianWeights(integrationSigma: number): number[] {
  const radius = Math.floor(4 * integrationSigma + 0.5);
  const weights = Array.from({length: radius + 1}, (_, distance) =>
    distance === 0 ? 1 : Math.exp(-0.5 * (distance / integrationSigma) ** 2)
  );
  const weightSum = 2 * weights.reduce((sum, weight) => sum + weight, 0) - 1;
  return weights.map(weight => weight / weightSum);
}
