// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getStudentTCriticalValue} from '../spatial-regression/gwr-student-t';

/** Maximum dates per transect, bounding the per-transect regression passes. */
export const GPU_SHORELINE_CHANGE_MAXIMUM_DATE_COUNT = 64;

export const SHORELINE_CHANGE_DEFAULT_ID = 'shoreline-change';
export const SECONDS_PER_JULIAN_YEAR = 31_557_600;
export const SHORELINE_CHANGE_CRITICAL_OFFSET = 3;

/** Float32 words in the per-frame parameter view for the shoreline change recipe. */
export const GPU_SHORELINE_CHANGE_PARAMETER_LENGTH =
  SHORELINE_CHANGE_CRITICAL_OFFSET + GPU_SHORELINE_CHANGE_MAXIMUM_DATE_COUNT - 2;

/** Settings packed into the per-frame shoreline change parameter view. */
export type GPUShorelineChangeSettings = {
  /** Reach on the landward side, in native coordinate units. May be zero. */
  landwardDistance: number;
  /** Reach on the seaward side, in native coordinate units. May be zero. */
  seawardDistance: number;
  /** Seaward side when looking along each baseline linestring's vertex order. */
  seawardSide: 'left' | 'right';
  /** Two-sided slope confidence level in (0, 1). Defaults to 0.95. */
  confidenceLevel?: number;
};

/**
 * Packs two non-negative reaches, the seaward side sign, and positive Student t critical values
 * for degrees of freedom 1 through 62. Computes the quantiles in binary64 before upload.
 */
export function getGPUShorelineChangeParameterValues(
  settings: GPUShorelineChangeSettings,
  values = new Float32Array(GPU_SHORELINE_CHANGE_PARAMETER_LENGTH)
): Float32Array {
  const id = SHORELINE_CHANGE_DEFAULT_ID;
  validateViewLength(id, 'parameter destination', values, GPU_SHORELINE_CHANGE_PARAMETER_LENGTH);
  const {landwardDistance, seawardDistance, seawardSide, confidenceLevel = 0.95} = settings;
  for (const [name, distance] of [
    ['landwardDistance', landwardDistance],
    ['seawardDistance', seawardDistance]
  ] as const) {
    validateFiniteNumber(id, name, distance);
    validateRequirement(
      id,
      distance >= 0 && Number.isFinite(Math.fround(distance)),
      `${name} must be non-negative and representable as finite float32`
    );
  }
  validateRequirement(
    id,
    Math.fround(landwardDistance) > 0 || Math.fround(seawardDistance) > 0,
    'landwardDistance and seawardDistance must include at least one positive float32 reach'
  );
  validateRequirement(
    id,
    seawardSide === 'left' || seawardSide === 'right',
    'seawardSide must be left or right'
  );
  validateRequirement(
    id,
    confidenceLevel > 0 && confidenceLevel < 1,
    'confidenceLevel must be in (0, 1)'
  );
  const packed = [landwardDistance, seawardDistance, seawardSide === 'left' ? 1 : -1];
  for (
    let degreesOfFreedom = 1;
    degreesOfFreedom <= GPU_SHORELINE_CHANGE_MAXIMUM_DATE_COUNT - 2;
    degreesOfFreedom++
  ) {
    const critical = Math.fround(getStudentTCriticalValue(1 - confidenceLevel, degreesOfFreedom));
    validateRequirement(
      id,
      critical > 0 && Number.isFinite(critical),
      'confidenceLevel must produce positive finite float32 Student t critical values'
    );
    packed.push(critical);
  }
  values.set(packed);
  return values;
}
