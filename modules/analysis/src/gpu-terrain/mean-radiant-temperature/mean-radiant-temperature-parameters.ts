// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-analysis/raster-band-utils';

/** Number of float32 settings read per submission. */
export const GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH = 12;

// Deliberately generous bounds for the outdoor model, also enforced on raw GPU parameter writes.
export const MAXIMUM_TEMPERATURE_KELVIN = 1000;
export const MAXIMUM_IRRADIANCE = 10_000;

/** One float32x4 row per panel, in up, north, east, south, west, down order. */
export const DIRECTIONAL_SURFACE_ROW_COUNT = 6;
export const DIRECTIONAL_SURFACE_WORDS_PER_ROW = 4;
/** The shader indexes scalar words with uint32, including any aligned binding prefix. */
export const MAXIMUM_DIRECTIONAL_SURFACE_BINDING_WORDS = 0xffffffff;

export const MEAN_RADIANT_TEMPERATURE_ID = 'mean-radiant-temperature';

export type GPUMeanRadiantTemperatureSettings = {
  /** Compass azimuth clockwise from north in degrees, in [0, 360]. */
  azimuthDegrees: number;
  /** Elevation of the sun center in degrees, in [-90, 90]. */
  altitudeDegrees: number;
  /** Open-site direct normal irradiance in W/m². */
  directNormalIrradiance: number;
  /** Open-site diffuse horizontal irradiance in W/m². */
  diffuseHorizontalIrradiance: number;
  /** Effective open-sky temperature in K before applying sky emissivity. */
  skyTemperatureKelvin: number;
  /** Representative ground skin temperature in K. */
  groundTemperatureKelvin: number;
  /** Representative wall skin temperature in K. */
  wallTemperatureKelvin: number;
  /** In [0, 1]. Defaults to 1 (e.g. if the effective sky temperature already includes emissivity). */
  skyEmissivity?: number;
  /** In [0, 1]. Defaults to 0.95. */
  groundEmissivity?: number;
  /** In [0, 1]. Defaults to 0.95. */
  wallEmissivity?: number;
  /** Shortwave diffuse reflectance in [0, 1]. Defaults to 0.15. */
  groundAlbedo?: number;
  /** Shortwave diffuse reflectance in [0, 1]. Defaults to 0.15. */
  wallAlbedo?: number;
};

type MeteorologicalField = readonly [
  name: keyof GPUMeanRadiantTemperatureSettings,
  minimum: number,
  maximum: number,
  defaultValue?: number
];

/** The table order defines the GPU parameter layout. */
export const MEAN_RADIANT_TEMPERATURE_FIELDS: readonly MeteorologicalField[] = [
  ['azimuthDegrees', 0, 360],
  ['altitudeDegrees', -90, 90],
  ['directNormalIrradiance', 0, MAXIMUM_IRRADIANCE],
  ['diffuseHorizontalIrradiance', 0, MAXIMUM_IRRADIANCE],
  ['skyTemperatureKelvin', 0, MAXIMUM_TEMPERATURE_KELVIN],
  ['groundTemperatureKelvin', 0, MAXIMUM_TEMPERATURE_KELVIN],
  ['wallTemperatureKelvin', 0, MAXIMUM_TEMPERATURE_KELVIN],
  ['skyEmissivity', 0, 1, 1],
  ['groundEmissivity', 0, 1, 0.95],
  ['wallEmissivity', 0, 1, 0.95],
  ['groundAlbedo', 0, 1, 0.15],
  ['wallAlbedo', 0, 1, 0.15]
];

/** Packs one meteorological snapshot. Target capacity after the first 12 values is left intact. */
export function getGPUMeanRadiantTemperatureParameterValues(
  settings: GPUMeanRadiantTemperatureSettings,
  target: Float32Array = new Float32Array(GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(
    MEAN_RADIANT_TEMPERATURE_ID,
    target,
    GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH
  );
  const values = MEAN_RADIANT_TEMPERATURE_FIELDS.map(([name, minimum, maximum, defaultValue]) => {
    const value = settings[name] ?? defaultValue ?? Number.NaN;
    validateRequirement(
      MEAN_RADIANT_TEMPERATURE_ID,
      Number.isFinite(value) && value >= minimum && value <= maximum,
      `${name} must be finite and in [${minimum}, ${maximum}]; received ${value}`
    );
    return value;
  });
  target.set(values);
  return target;
}
