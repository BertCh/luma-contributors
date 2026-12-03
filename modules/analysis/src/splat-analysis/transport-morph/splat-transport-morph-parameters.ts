// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPLAT_TRANSPORT_MORPH_ID = 'gpu-splat-transport-morph';

/** Bounds the dense pair table and fits either marginal in one workgroup. */
export const GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS = 64;
/** Each sweep uses five graph commands. */
export const GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS = 256;
/** Parameter words in [t, epsilon, tolerance] order. */
export const GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH = 3;

/** Bounds the scene-wide count reduction and the number of independent solver dispatch chains. */
export const GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCKS = 64;
/** Keeps 17-bit marginal reduction limbs exact in float32 and their scaled carries in uint32. */
export const GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCK_ROWS = 128;
/** One lane per pair in an 8 by 8 tile; edge tiles do not allocate padded pair rows. */
export const MORPH_PAIR_TILE_SIDE = 8;

// Absolute bounds keep the covariance, squared coordinate differences and interpolation normal.
// The within-splat scale ratio bounds the condition number of the pair's polar factorization.
export const MORPH_MINIMUM_SCALE = Math.fround(1e-6);
export const MORPH_MAXIMUM_SCALE = 1e6;
export const MORPH_MAXIMUM_POSITION = 1e6;
export const MORPH_MAXIMUM_SCALE_RATIO = 64;
// Bounds cancellation when adding the log kernel and its dual potentials in float32.
export const MORPH_MAXIMUM_SCALED_COST = 1024;
export const MORPH_MINIMUM_EPSILON = Math.fround(1e-20);
export const MORPH_MAXIMUM_EPSILON = (2 - 2 ** -23) * 2 ** 127;
export const MORPH_MINIMUM_TOLERANCE = Math.fround(1e-6);

export type GPUSplatTransportMorphSettings = {
  /** Interpolation fraction in [0, 1]. Default 0.5. */
  t?: number;
  /** Positive entropy strength in squared scene units. Default 1. */
  epsilon?: number;
  /** Maximum absolute probability error in either marginal. Default 1e-5. */
  tolerance?: number;
};

/** Packs per-frame settings for a caller-owned float32 GPUParameterBuffer. */
export function getGPUSplatTransportMorphParameterValues(
  settings: GPUSplatTransportMorphSettings = {}
): Float32Array {
  const {t = 0.5, epsilon = 1, tolerance = 1e-5} = settings;
  validateFiniteNumber(SPLAT_TRANSPORT_MORPH_ID, 't', t, 0, 1);
  validateFiniteNumber(
    SPLAT_TRANSPORT_MORPH_ID,
    'epsilon',
    epsilon,
    MORPH_MINIMUM_EPSILON,
    MORPH_MAXIMUM_EPSILON
  );
  validateFiniteNumber(
    SPLAT_TRANSPORT_MORPH_ID,
    'tolerance',
    tolerance,
    MORPH_MINIMUM_TOLERANCE,
    1
  );
  return new Float32Array([t, epsilon, tolerance]);
}
