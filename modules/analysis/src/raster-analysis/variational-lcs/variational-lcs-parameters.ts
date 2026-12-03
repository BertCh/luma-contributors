// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPURasterContext,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VARIATIONAL_LCS_ID = 'variational-hyperbolic-lcs';

/** Float32 words in the affine and tracing parameter view. */
export const GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH = 12;

/** Bounds the serial integration steps in each direction of a seed. */
export const GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS = 256;

/** Axes share this bound so pixel coordinates and stencil offsets fit exactly in float32. */
export const MAXIMUM_GRID_AXIS = 65535;
/** Five derivative words per cell fit within a default WebGPU storage binding. */
export const MAXIMUM_GRID_CELL_COUNT = 4194304;
/** Bounds scans over seeds, including when the iteration budget is zero. */
export const MAXIMUM_SEED_COUNT = 1048576;
/** Bounds the per-seed trace scratch binding to 64 MiB. */
export const MAXIMUM_TRACE_WORD_COUNT = 16777216;
/** Eight float32 unit roundoffs bound CPU packing and GPU replay determinant error. */
export const LCS_AFFINE_DETERMINANT_ERROR_FACTOR = 2 ** -21;

export function resolveVariationalLCSSpatialContext(id: string, context?: GPUSpatialContext) {
  return resolveGPUSpatialContext(`${id} spatialContext`, context, {
    ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
    measure: 'distance'
  });
}

/** Floating-point controls in the common planar coordinate frame. */
export type GPUVariationalHyperbolicLCSSettings = {
  /** RK2 arc length. The displacement along each pixel axis must be at most half a cell. */
  stepLength: number;
  /** Require (lambda2 - lambda1) > relativeEigenvalueGap * lambda2. Defaults to 1e-5. */
  relativeEigenvalueGap?: number;
  /** Absolute tolerance on the normal derivative of lambda2, in inverse length. */
  normalGradientTolerance?: number;
  /** Require strictly more negative normal curvature than this magnitude, in inverse length squared. */
  minimumNormalCurvature?: number;
  /** Subtracted from the grid origin before float32 packing. Seeds and returned lines use this frame. */
  localOrigin?: readonly [number, number];
};

export function resolveVariationalLCSGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode?: GPURasterCellSizeMode,
  localOrigin?: readonly [number, number]
): Float32Array {
  validateRequirement(
    id,
    cellSizeMode === undefined || cellSizeMode === 'uniform',
    'cellSizeMode must be uniform for a planar Euclidean deformation tensor'
  );
  const packed = resolveGPURasterContext(id, {grid, cellSizeMode, localOrigin}).parameterValues;
  const [, , columnX, rowX, columnY, rowY, determinant] = packed;
  const diagonalProduct = Math.fround(columnX * rowY);
  const crossProduct = Math.fround(rowX * columnY);
  const reconstructed = Math.fround(diagonalProduct - crossProduct);
  const error = Math.fround(
    Math.max(Math.abs(diagonalProduct), Math.abs(crossProduct)) *
      LCS_AFFINE_DETERMINANT_ERROR_FACTOR
  );
  validateRequirement(
    id,
    Number.isFinite(reconstructed) &&
      Math.abs(determinant) > error &&
      Math.abs(Math.fround(determinant - reconstructed)) <= error,
    'grid.affine determinant must agree with its float32 axes within the product rounding bound and exceed that bound in magnitude'
  );
  return packed;
}

/** Checks the common direct and named graph shapes before declaring storage. */
export function validateVariationalLCSGridShape(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode | undefined,
  maximumIterations: number
): number {
  validateCapacity(id, 'grid.width', grid.width, 5, MAXIMUM_GRID_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 5, MAXIMUM_GRID_AXIS);
  const cellCount = grid.width * grid.height;
  validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_GRID_CELL_COUNT);
  resolveVariationalLCSGrid(id, grid, cellSizeMode, [grid.affine[2], grid.affine[5]]);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS
  );
  return cellCount;
}

/**
 * Packs the center of cell (0, 0), affine axes, signed determinant, padding, step length,
 * relative eigengap, gradient tolerance and curvature magnitude. Use a float32 GPUParameterBuffer
 * for replay. Keep the dimensions and pixel interpretation unchanged when repacking an affine.
 */
export function getGPUVariationalHyperbolicLCSParameterValues(
  settings: GPUVariationalHyperbolicLCSSettings,
  grid: GPURasterMetadata,
  destination = new Float32Array(GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH)
): Float32Array {
  const id = VARIATIONAL_LCS_ID;
  validateRequirement(
    id,
    destination.length >= GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH,
    'destination must hold at least 12 float32 words'
  );
  const affine = resolveVariationalLCSGrid(id, grid, 'uniform', settings.localOrigin);
  const [, , columnX, rowX, columnY, rowY, determinant] = affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const [originX, originY] = settings.localOrigin ?? [0, 0];
  const centerX = grid.affine[2] - originX + shift * (columnX + rowX);
  const centerY = grid.affine[5] - originY + shift * (columnY + rowY);
  validateFiniteNumber(id, 'grid.affine center x relative to localOrigin', centerX);
  validateFiniteNumber(id, 'grid.affine center y relative to localOrigin', centerY);
  validateFiniteNumber(id, 'grid.affine inverse column x', rowY / determinant);
  validateFiniteNumber(id, 'grid.affine inverse column y', -columnY / determinant);
  validateFiniteNumber(id, 'grid.affine inverse row x', -rowX / determinant);
  validateFiniteNumber(id, 'grid.affine inverse row y', columnX / determinant);
  const maximumInverseRowNorm = Math.max(
    Math.hypot(rowY / determinant, rowX / determinant),
    Math.hypot(columnY / determinant, columnX / determinant)
  );
  const stepLength = Math.fround(settings.stepLength);
  const relativeEigenvalueGap = settings.relativeEigenvalueGap ?? 1e-5;
  const normalGradientTolerance = settings.normalGradientTolerance ?? 1e-4;
  const minimumNormalCurvature = settings.minimumNormalCurvature ?? 0;
  validateRequirement(
    id,
    Number.isFinite(stepLength) && stepLength > 0 && stepLength * maximumInverseRowNorm <= 0.5,
    'stepLength must be positive in float32 and at most 0.5 / maximum inverse-affine row norm'
  );
  validateFiniteNumber(id, 'relativeEigenvalueGap', relativeEigenvalueGap, 0, 1);
  validateFiniteNumber(id, 'normalGradientTolerance', normalGradientTolerance, 0);
  validateFiniteNumber(id, 'minimumNormalCurvature', minimumNormalCurvature, 0);
  destination.set(affine);
  destination[0] = centerX;
  destination[1] = centerY;
  destination.set(
    [stepLength, relativeEigenvalueGap, normalGradientTolerance, minimumNormalCurvature],
    8
  );
  return destination;
}
