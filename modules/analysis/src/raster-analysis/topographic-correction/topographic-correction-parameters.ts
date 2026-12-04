// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Float32 words read from the parameter view. */
export const GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH = 2;

/** Keep the division threshold above the incidence kernel's float32 error budget. */
export const GPU_RASTER_TOPOGRAPHIC_CORRECTION_MINIMUM_COSINE = Math.fround(1e-6);

/** Per-pixel diagnostic bits. Zero indicates a valid corrected value. */
export const GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS = Object.freeze({
  /** Missing terrain, missing sun data, or an angle outside its documented range. */
  invalidGeometry: 1,
  /** Sun below the horizon or local incidence below the negative grazing threshold. */
  shadow: 2,
  /** Sun on or above the horizon, with horizontal illumination or local incidence near zero. */
  grazing: 4,
  /** The parameter view contains a nonfinite coefficient or an out-of-range threshold. */
  invalidParameters: 8,
  /** The source band is masked, nodata, or nonfinite before or after calibration. */
  invalidReflectance: 16,
  /** Small shifted denominator magnitude or an unsafe float32 correction magnitude. */
  undefinedCorrection: 32
});

/** Per-frame settings for one band. */
export type GPURasterTopographicCorrectionSettings = {
  /** Finite band-specific C (regression intercept divided by slope). Zero selects cosine correction. */
  cCoefficient?: number;
  /** Minimum usable cosine. Defaults to 0.0001 and must be in [1e-6, 1) after float32 rounding. */
  minimumCosine?: number;
};

/** Packs `[cCoefficient, minimumCosine]` for a caller-owned GPUParameterBuffer. */
export function getGPURasterTopographicCorrectionParameterValues(
  settings: GPURasterTopographicCorrectionSettings = {},
  target: Float32Array = new Float32Array(GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH)
): Float32Array {
  const name = 'getGPURasterTopographicCorrectionParameterValues';
  validateParameterTarget(name, target, GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH);
  const coefficient = settings.cCoefficient ?? 0;
  const minimumCosine = settings.minimumCosine ?? 1e-4;
  validateFiniteNumber(name, 'cCoefficient', coefficient);
  validateRequirement(
    name,
    typeof minimumCosine === 'number' &&
      Math.fround(minimumCosine) >= GPU_RASTER_TOPOGRAPHIC_CORRECTION_MINIMUM_COSINE &&
      Math.fround(minimumCosine) < 1,
    'minimumCosine must be in [1e-6, 1) after float32 rounding'
  );
  target[0] = coefficient;
  target[1] = minimumCosine;
  return target;
}
