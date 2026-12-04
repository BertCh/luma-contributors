// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Three float32 words ordered as [epsilon, smoothing, searchRadius]. */
export const GPU_LOCAL_RBF_PARAMETER_LENGTH = 3;
/** Smallest positive float32 setting that does not round to zero when packed. */
const MINIMUM_POSITIVE_PARAMETER = 2 ** -149;
/** Largest finite float32 setting. */
const MAXIMUM_FINITE_PARAMETER = 3.4028234663852886e38;
/** Finite shader equivalent of an omitted or infinite radius on the scalar route. @internal */
export const LOCAL_RBF_UNBOUNDED_SEARCH_RADIUS = 3.402823e38;

/** Per-submission settings for GPULocalRBF. */
export type GPULocalRBFSettings = {
  /** Positive multiplier of radial distance. Defaults to 1. */
  epsilon?: number;
  /** Nonnegative diagonal regularizer. Defaults to 0. Per-sample smoothing takes precedence. */
  smoothing?: number;
  /** Positive radius in native planar units. Omit it or supply Infinity for an unbounded search. */
  searchRadius?: number;
};

/** Packs validated settings for a caller-owned float32 GPUParameterBuffer. */
export function getGPULocalRBFParameterValues(settings: GPULocalRBFSettings = {}): Float32Array {
  const id = 'local-rbf';
  const epsilon = settings.epsilon ?? 1;
  const smoothing = settings.smoothing ?? 0;
  const {searchRadius = Infinity} = settings;
  const encodedRadius =
    searchRadius === Infinity ? LOCAL_RBF_UNBOUNDED_SEARCH_RADIUS : searchRadius;
  validateFiniteNumber(
    id,
    'epsilon',
    epsilon,
    MINIMUM_POSITIVE_PARAMETER,
    MAXIMUM_FINITE_PARAMETER
  );
  validateFiniteNumber(id, 'smoothing', smoothing, 0, MAXIMUM_FINITE_PARAMETER);
  // A negative number that rounds to -0 is still outside the scalar smoothing contract.
  validateRequirement(id, smoothing >= 0, 'smoothing must be nonnegative');
  validateFiniteNumber(
    id,
    'searchRadius',
    encodedRadius,
    MINIMUM_POSITIVE_PARAMETER,
    MAXIMUM_FINITE_PARAMETER
  );
  return Float32Array.of(epsilon, smoothing, encodedRadius);
}
