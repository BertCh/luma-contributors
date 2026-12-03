// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getTypedArrayName,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Two comparison members distinct from the member being scored. */
export const MINIMUM_CONTOUR_BOXPLOT_MEMBERS = 3;

/** Bounds all-pairs work, the topology graph fan-out and the per-cell member bitset. */
export const MAXIMUM_CONTOUR_BOXPLOT_MEMBERS = 16;

/** Bounds the pair indicator matrix to 241 × 65,536 float32 values, below 64 MiB. */
export const MAXIMUM_CONTOUR_BOXPLOT_CELLS = 65_536;

/** Bounds the number of unrolled connected-component rounds for each solve. */
export const MAXIMUM_CONTOUR_BOXPLOT_ITERATIONS = 64;
export const DEFAULT_CONTOUR_BOXPLOT_ITERATIONS = 16;
export const CONTOUR_BOXPLOT_MISSING_MEMBER = 0xffffffff;

export const CONTOUR_BOXPLOT_ISOVALUE_WORD = 0;
export const CONTOUR_BOXPLOT_EPSILON_WORD = 1;
export const GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH = 2;

/** The high bit is disjoint from the foreground bits for all supported member counts. */
export const CONTOUR_BOXPLOT_UNOBSERVED_WGSL = 'const UNOBSERVED: u32 = 0x80000000u;';

export type GPUContourBoxplotParameters = {
  /** Calibrated finite float32 threshold. Cells strictly above it belong to the iso-region. */
  isovalue: number;
  /** Strict upper bound on either directional mismatch fraction. Zero means exact containment. */
  epsilon?: number;
};

/**
 * Packs [isovalue, epsilon] for a float32 GPUParameterBuffer. Epsilon defaults to zero.
 * Any destination entries beyond the two parameter words are preserved.
 */
export function getGPUContourBoxplotParameterValues(
  parameters: GPUContourBoxplotParameters,
  destination = new Float32Array(GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUContourBoxplotParameterValues';
  validateRequirement(
    id,
    getTypedArrayName(destination) === 'Float32Array',
    'destination must be a Float32Array'
  );
  validateParameterTarget(id, destination, GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH);
  const {isovalue, epsilon = 0} = parameters;
  validateFiniteNumber(id, 'isovalue', isovalue);
  validateFiniteNumber(id, 'epsilon', epsilon, 0, 1);
  destination[CONTOUR_BOXPLOT_ISOVALUE_WORD] = isovalue;
  destination[CONTOUR_BOXPLOT_EPSILON_WORD] = epsilon;
  return destination;
}
