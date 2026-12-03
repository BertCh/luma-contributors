// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPARSE_FACILITY_LOCATION_OPERATION = 'GPUSparseFacilityLocation';
/** Portable tree width for the coverage walk and swap score workgroups. */
export const SPARSE_FACILITY_WORKGROUP_SIZE = 64;
/** Together with the row cap, these bounds leave headroom for float32 weighted swap sums. */
export const SPARSE_FACILITY_MAXIMUM_WEIGHT = 2 ** 39;
export const SPARSE_FACILITY_MINIMUM_GRID_SPAN = 2 ** -126;
export const SPARSE_FACILITY_MINIMUM_CUTOFF = 2 ** -63;
export const SPARSE_FACILITY_MAXIMUM_CUTOFF = 2 ** 39;
/** Bounds the radius search, per-row state, and objective ranges. */
export const SPARSE_FACILITY_MAXIMUM_ROWS = 2 ** 20;
/** Caps the grid and CSR allocations before device-specific preflight. */
export const SPARSE_FACILITY_MAXIMUM_GRID_CELLS = 2 ** 20;
export const SPARSE_FACILITY_MAXIMUM_ENTRIES = 2 ** 24;
/** Bounds unrolled greedy stages, swap score slots, and independent starts. */
export const SPARSE_FACILITY_MAXIMUM_OPEN_COUNT = 64;
export const SPARSE_FACILITY_MAXIMUM_STARTS = 8;
export const SPARSE_FACILITY_MAXIMUM_PAIRS = 2 ** 24;

/** Number of float32 words in the caller's parameters view. */
export const GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH = 5;

export type GPUSparseFacilityLocationSettings = {
  /** Inclusive demand-grid extent in native planar units. Each float32 span must be finite and at least 2^-126 even if subnormal endpoints flush. */
  bounds: readonly [number, number, number, number];
  /** Inclusive Euclidean cutoff in the same units. */
  cutoffDistance: number;
};

/** Packs per-frame bounds and cutoff for a float32 GPUParameterBuffer. */
export function getGPUSparseFacilityLocationParameterValues(
  settings: GPUSparseFacilityLocationSettings
): Float32Array {
  const {bounds, cutoffDistance} = settings;
  const [minimumX, minimumY, maximumX, maximumY] = bounds.map(Math.fround);
  const flushBound = (bound: number) =>
    Math.abs(bound) < SPARSE_FACILITY_MINIMUM_GRID_SPAN ? 0 : bound;
  const spans = [
    Math.fround(maximumX - minimumX),
    Math.fround(maximumY - minimumY),
    Math.fround(flushBound(maximumX) - flushBound(minimumX)),
    Math.fround(flushBound(maximumY) - flushBound(minimumY))
  ];
  validateRequirement(
    SPARSE_FACILITY_LOCATION_OPERATION,
    [minimumX, minimumY, maximumX, maximumY].every(Number.isFinite) &&
      spans.every(span => Number.isFinite(span) && span >= SPARSE_FACILITY_MINIMUM_GRID_SPAN),
    'bounds must have finite float32 endpoints and finite float32 spans of at least 2^-126 after rounding and subnormal flushing'
  );
  const cutoff = Math.fround(cutoffDistance);
  validateRequirement(
    SPARSE_FACILITY_LOCATION_OPERATION,
    cutoff >= SPARSE_FACILITY_MINIMUM_CUTOFF && cutoff <= SPARSE_FACILITY_MAXIMUM_CUTOFF,
    `cutoffDistance must be from ${SPARSE_FACILITY_MINIMUM_CUTOFF} through ${SPARSE_FACILITY_MAXIMUM_CUTOFF}`
  );
  return Float32Array.of(minimumX, minimumY, maximumX, maximumY, cutoff);
}
