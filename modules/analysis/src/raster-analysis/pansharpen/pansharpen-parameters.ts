// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Four ordered intensity weights, followed by HPF gain and ERGAS resolution ratio. */
export const GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH = 6;
export const RASTER_PANSHARPEN_ID = 'raster-pansharpen';

/** Spectral vectors fit in one four-component float32 row and can be interpreted as quaternions. */
export const MAXIMUM_RASTER_PANSHARPEN_BAND_COUNT = 4;

export type GPURasterPansharpenMethod = 'brovey' | 'fast-ihs' | 'gram-schmidt' | 'hpf';

/** Per-frame numeric settings for {@link GPURasterPansharpen}. */
export type GPURasterPansharpenSettings = {
  /**
   * Nonnegative weights keyed by multispectral band ID. Supply every band exactly once and at
   * least one positive weight. Defaults to equal weights. Used by Brovey, fast IHS and GS.
   */
  bandWeights?: Readonly<Record<string, number>>;
  /** Nonnegative finite multiplier for the high-pass residual. Defaults to 1. */
  injectionGain?: number;
  /**
   * Fine PAN ground sample distance divided by native coarse MS ground sample distance, in
   * (0, 1]. For example, use 0.25 for 1 m PAN and 4 m MS. Defaults to 1.
   */
  resolutionRatio?: number;
};

export function validatePansharpenBandIds(
  id: string,
  name: string,
  bandIds: readonly string[]
): void {
  validateCapacity(id, `${name}.length`, bandIds.length, 2, MAXIMUM_RASTER_PANSHARPEN_BAND_COUNT);
  validateRequirement(
    id,
    bandIds.every(bandId => typeof bandId === 'string' && bandId.length > 0) &&
      new Set(bandIds).size === bandIds.length,
    `${name} must contain unique, nonempty band IDs`
  );
}

/**
 * Packs settings for a caller-owned float32 GPUParameterBuffer. Supply IDs in multispectral
 * input order. Active weights share a power-of-two scale and the shader divides by their sum
 * after forming the weighted numerator. Unused slots are zero.
 */
export function getGPURasterPansharpenParameterValues(
  bandIds: readonly string[],
  settings: GPURasterPansharpenSettings = {},
  destination: Float32Array = new Float32Array(GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH)
): Float32Array {
  const id = RASTER_PANSHARPEN_ID;
  validatePansharpenBandIds(id, 'bandIds', bandIds);
  validateRequirement(
    id,
    destination instanceof Float32Array &&
      destination.length >= GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH} float32 values`
  );
  const {bandWeights, injectionGain = 1, resolutionRatio = 1} = settings;
  validateFiniteNumber(id, 'injectionGain', injectionGain, 0);
  validateFiniteNumber(id, 'resolutionRatio', resolutionRatio, 0, 1);
  validateRequirement(
    id,
    Math.fround(resolutionRatio) > 0 && resolutionRatio <= 1,
    'resolutionRatio must be in (0, 1] with a positive float32 representation'
  );
  if (bandWeights !== undefined) {
    validateRequirement(
      id,
      bandWeights !== null &&
        Object.keys(bandWeights).length === bandIds.length &&
        bandIds.every(bandId => Object.hasOwn(bandWeights, bandId)),
      'bandWeights must contain exactly one weight for each band ID'
    );
  }
  const weights = bandIds.map(bandId => {
    const weight = bandWeights === undefined ? 1 : bandWeights[bandId];
    validateFiniteNumber(id, `bandWeights.${bandId}`, weight, 0);
    validateRequirement(id, weight >= 0, `bandWeights.${bandId} must be nonnegative`);
    return weight;
  });
  const maximumWeight = Math.max(...weights);
  validateRequirement(id, maximumWeight > 0, 'bandWeights must contain a positive weight');
  // Leave headroom for the sum of four products. Binary scaling retains the weight ratios up
  // to the precision of the destination, and also handles uniformly tiny positive weights.
  const weightScale = 2 ** (Math.floor(Math.log2(maximumWeight)) + 3);
  destination.fill(0, 0, MAXIMUM_RASTER_PANSHARPEN_BAND_COUNT);
  weights.forEach((weight, index) => {
    destination[index] = weight / weightScale;
  });
  destination[4] = injectionGain;
  destination[5] = resolutionRatio;
  return destination;
}
