// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_SOLAR_IRRADIANCE_SUN_TABLE_STRIDE} from '../terrain-illumination/gpu-solar-irradiance';

export const URBAN_SUN_JOURNEY_ID = 'urban-sun-journey';
export const URBAN_SUN_DIRECTION_COUNT = 8;

/** A weighted solar interval with direct normal irradiance in W/m². */
export type UrbanSunStep = Readonly<{
  azimuthDegrees: number;
  altitudeDegrees: number;
  durationHours: number;
  directNormalIrradiance: number;
}>;

// Bound the work in one per-cell solar accumulation dispatch.
const MAXIMUM_STEP_COUNT = 96;
// Each interval represents at most a solar day.
const MAXIMUM_INTERVAL_HOURS = 24;
// Generous upper bound for the synthetic shortwave inputs in W/m².
const MAXIMUM_IRRADIANCE = 2000;
const SECTOR_DEGREES = 360 / URBAN_SUN_DIRECTION_COUNT;
// WGSL may flush subnormal floats to zero during arithmetic.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** Build and validate a sun table once, with the same float32 durations used on the GPU. */
export function createUrbanSunPlan(
  steps: readonly UrbanSunStep[],
  diffuseIrradiance = 0,
  id: string = URBAN_SUN_JOURNEY_ID
) {
  validateRequirement(id, Array.isArray(steps), 'steps must be an array of solar intervals');
  validateCapacity(id, 'steps.length', steps.length, 1, MAXIMUM_STEP_COUNT);
  validateFiniteNumber(id, 'diffuseIrradiance', diffuseIrradiance, 0, MAXIMUM_IRRADIANCE);
  const sunTable = new Float32Array(steps.length * GPU_SOLAR_IRRADIANCE_SUN_TABLE_STRIDE);
  let daylightHours = 0;
  for (let index = 0; index < steps.length; index++) {
    const step = steps[index];
    const path = `steps[${index}]`;
    validateRequirement(
      id,
      step !== null && typeof step === 'object' && !Array.isArray(step),
      `${path} must be a solar interval object`
    );
    const {azimuthDegrees, altitudeDegrees, durationHours, directNormalIrradiance} = step;
    validateRequirement(
      id,
      Number.isFinite(azimuthDegrees) &&
        Number.isInteger(azimuthDegrees / SECTOR_DEGREES) &&
        azimuthDegrees >= 0 &&
        azimuthDegrees < 360,
      `${path}.azimuthDegrees must be a finite numeric multiple of ${SECTOR_DEGREES} in [0, 360)`
    );
    validateFiniteNumber(id, `${path}.altitudeDegrees`, altitudeDegrees, -90, 90);
    const roundedAltitude = Math.fround(altitudeDegrees);
    validateRequirement(
      id,
      altitudeDegrees === 0 || Math.abs(roundedAltitude) >= MINIMUM_NORMAL_FLOAT32,
      `${path}.altitudeDegrees must be zero or normal in float32 (magnitude at least 2^-126)`
    );
    validateFiniteNumber(
      id,
      `${path}.durationHours`,
      durationHours,
      MINIMUM_NORMAL_FLOAT32,
      MAXIMUM_INTERVAL_HOURS
    );
    validateFiniteNumber(
      id,
      `${path}.directNormalIrradiance`,
      directNormalIrradiance,
      0,
      MAXIMUM_IRRADIANCE
    );
    const roundedDuration = Math.fround(durationHours);
    sunTable.set(
      [azimuthDegrees, roundedAltitude, roundedDuration, directNormalIrradiance],
      index * GPU_SOLAR_IRRADIANCE_SUN_TABLE_STRIDE
    );
    if (roundedAltitude > 0) {
      daylightHours += roundedDuration;
    }
  }
  return {
    daylightHours,
    diffuseIrradiance: Math.fround(diffuseIrradiance),
    sunTable,
    stepCount: steps.length
  };
}
