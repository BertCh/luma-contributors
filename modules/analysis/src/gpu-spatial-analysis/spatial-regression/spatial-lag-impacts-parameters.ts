// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Float32 layout: [rhoBound]. */
export const GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH = 1;

/** The smallest positive and largest finite values that a float32 bound can encode. */
const SPATIAL_LAG_MINIMUM_BOUND = 2 ** -149;
const SPATIAL_LAG_MAXIMUM_BOUND = 3.4028234663852886e38;

/** Per-submission settings for spatial lag impacts. */
export type GPUSpatialLagImpactsSettings = {
  /** Exclusive upper bound on abs(rho) * infinityNorm, default 1. */
  rhoBound?: number;
};

/** Packs a validated bound for a caller-owned float32 GPUParameterBuffer. */
export function getGPUSpatialLagImpactsParameterValues(
  settings: GPUSpatialLagImpactsSettings = {}
): Float32Array {
  return Float32Array.of(
    resolveSpatialLagImpactsBound(
      'getGPUSpatialLagImpactsParameterValues',
      settings.rhoBound,
      false
    )
  );
}

/** Validate construction settings before the GPU or CPU graph resolves any parameter rows. @internal */
export function resolveSpatialLagImpactsBound(
  id: string,
  rhoBound: number | undefined,
  hasParameters: boolean
): number {
  validateRequirement(
    id,
    rhoBound === undefined || !hasParameters,
    'rhoBound and parameters are mutually exclusive'
  );
  const bound = rhoBound ?? 1;
  validateFiniteNumber(id, 'rhoBound', bound, SPATIAL_LAG_MINIMUM_BOUND, SPATIAL_LAG_MAXIMUM_BOUND);
  return Math.fround(bound);
}
