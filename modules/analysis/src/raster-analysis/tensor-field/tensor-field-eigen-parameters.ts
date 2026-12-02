// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** @internal Default ID for validation and graph node names. */
export const TENSOR_FIELD_EIGEN_ID = 'tensor-field-eigen';
/** Largest batch addressable by uint32 indices even with 63 prefix words in an aligned binding. */
export const GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT = Math.floor((0xffffffff - 63) / 9);
/** Bounds the per-invocation work of the cyclic Jacobi eigensolver. */
export const GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS = 10;
/** Bounds the two walks used to smooth a structure tensor to 81 neighbors each. */
export const GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4;
/** One float32 word, the relative Jacobi convergence tolerance. */
export const GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH = 1;
/** Default residual tolerance relative to the diagonal norm in the shared Jacobi solver. */
export const GPU_TENSOR_FIELD_EIGEN_DEFAULT_TOLERANCE = 1e-6;
/** @internal Reject loose tolerances that would make a visibly nondiagonal tensor pass. */
export const TENSOR_FIELD_EIGEN_MAXIMUM_TOLERANCE = Math.fround(1e-3);

/** Bits in the per-row validity word. An invalid row has word zero. */
export const GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS = Object.freeze({
  validity: 1,
  converged: 2,
  iterationLimitReached: 4,
  iterationCountShift: 8,
  iterationCountMask: 0xf00
});

/** Per-frame settings for a tensor decomposition. */
export type GPUTensorFieldEigenParameterOptions = {
  /** Relative residual tolerance in [0, 1e-3]. Zero requests a diagonal iterate. */
  convergenceTolerance?: number;
};

/** Packs the relative tolerance for a caller-owned float32 parameters view or GPUParameterBuffer. */
export function getGPUTensorFieldEigenParameterValues(
  options: GPUTensorFieldEigenParameterOptions = {},
  target = new Float32Array(GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH)
): Float32Array {
  const tolerance = options.convergenceTolerance ?? GPU_TENSOR_FIELD_EIGEN_DEFAULT_TOLERANCE;
  validateRequirement(
    TENSOR_FIELD_EIGEN_ID,
    Number.isFinite(tolerance) &&
      tolerance >= 0 &&
      tolerance <= TENSOR_FIELD_EIGEN_MAXIMUM_TOLERANCE,
    'convergenceTolerance must be finite and in [0, 1e-3] at float32 precision'
  );
  validateRequirement(
    TENSOR_FIELD_EIGEN_ID,
    target.length >= GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH,
    `target must have at least ${GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH} float32 rows`
  );
  target[0] = tolerance;
  return target;
}

/** @internal Validates the local Jacobi loop bound shared by the command and operation forms. */
export function validateTensorFieldEigenShape(
  id: string,
  dimension: number,
  tensorCount: number,
  maximumIterations: number,
  countName = 'tensorCount'
): void {
  validateCapacity(id, 'dimension', dimension, 2, 3);
  validateCapacity(id, countName, tensorCount, 0, GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS
  );
}
