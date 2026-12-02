// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-analysis/raster-band-utils';

/** One float32 word containing the elevation mask in degrees. */
export const GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH = 1;

/** Smallest uploaded float32 azimuth that selects each next sector. @internal */
export function getSkyVisibilitySectorBoundaries(directionCount: number): Float32Array {
  const boundaries = new Float32Array(directionCount);
  const bits = new Uint32Array(boundaries.buffer);
  for (let sector = 0; sector < directionCount; sector++) {
    const numerator = 180 + 360 * sector;
    boundaries[sector] = numerator / directionCount;
    // The binary64 product is exact for a float32 angle and an integer count up to 64.
    if (boundaries[sector] * directionCount < numerator) bits[sector]++;
  }
  return boundaries;
}

/** Per-frame settings for satellite visibility. */
export type GPUSkyVisibilityDilutionSettings = {
  /** Minimum satellite elevation, inclusive, in degrees in [0, 90]. */
  elevationMaskDegrees: number;
};

/** Packs the inclusive elevation mask for a caller-owned GPUParameterBuffer. */
export function getGPUSkyVisibilityDilutionParameterValues(
  settings: GPUSkyVisibilityDilutionSettings,
  target = new Float32Array(GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH)
): Float32Array {
  const packer = 'getGPUSkyVisibilityDilutionParameterValues';
  const {elevationMaskDegrees} = settings;
  validateRequirement(
    packer,
    Number.isFinite(elevationMaskDegrees) &&
      elevationMaskDegrees >= 0 &&
      elevationMaskDegrees <= 90,
    'elevationMaskDegrees must be finite and in [0, 90]'
  );
  validateParameterTarget(packer, target, GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH);
  target[0] = elevationMaskDegrees;
  return target;
}
