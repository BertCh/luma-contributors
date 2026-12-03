// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const PROBABILISTIC_GEOMETRY_ID = 'probabilistic-geometry';
export const PROBABILISTIC_GEOMETRY_PARAMETER_LENGTH = 2;

// Bounds scalar reductions and the total size of per-draw classification scratch.
export const MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT = 1_048_576;
export const MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT = 1_048_576;
// Bound replication of the hierarchy for luma.gl's aligned pairwise classifier (8 MiB vertices).
export const MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS = 1_048_576;
// Also bounds the lane-strided segmented reduction and its packed vote sum.
export const MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT = 4096;
export const DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT = 1024;

// Limits the upstream predicate's per-draw ring and edge work.
export const MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR = 8;
export const MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR = 16;
export const MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR = 256;

// Bounds the per-vertex covariance dot product and keeps the summed squared loadings finite.
export const MAXIMUM_PROBABILISTIC_GEOMETRY_COVARIANCE_FACTORS = 16;

/**
 * Packs the mutable uint32 [seed, scenario] view for the polygon predicate. Write these values
 * into a GPUParameterBuffer to reseed a compiled graph or select another Philox scenario.
 */
export function getGPUProbabilisticGeometryParameterValues(
  seed: number = 0,
  scenario: number = 0
): Uint32Array {
  validateCapacity(PROBABILISTIC_GEOMETRY_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(PROBABILISTIC_GEOMETRY_ID, 'scenario', scenario, 0, 0xffffffff);
  return new Uint32Array([seed, scenario]);
}
