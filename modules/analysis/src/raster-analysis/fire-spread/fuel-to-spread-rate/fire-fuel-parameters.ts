// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-band-utils';

export const GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH = 3;

/** Domain bounds for a shallow dead surface bed and the float32 single-class equations. */
export const MINIMUM_BED_DEPTH_METERS = 0.015625;
export const MAXIMUM_BED_DEPTH_METERS = 2;
export const MINIMUM_SURFACE_AREA_TO_VOLUME_PER_METER = 100;
export const MAXIMUM_SURFACE_AREA_TO_VOLUME_PER_METER = 10000;
export const MINIMUM_MOISTURE_OF_EXTINCTION = 0.0625;
export const MAXIMUM_MOISTURE_OF_EXTINCTION = 1;

/** Uniform fuel-bed properties. Load and moisture vary per cell. */
export type GPURasterFireFuelSettings = {
  /** Depth in meters, in [0.015625, 2]. */
  fuelBedDepthMeters: number;
  /** Particle surface area divided by volume in inverse meters, in [100, 10000]. */
  surfaceAreaToVolumePerMeter: number;
  /** Moisture of extinction in kg water/kg oven-dry fuel, in [0.0625, 1]. */
  moistureOfExtinction: number;
};

/** Writes `[fuelBedDepthMeters, surfaceAreaToVolumePerMeter, moistureOfExtinction]` for GPU replay. */
export function getGPURasterFireFuelParameterValues(
  settings: GPURasterFireFuelSettings,
  target = new Float32Array(GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterFireFuelParameterValues';
  validateParameterTarget(id, target, GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH);
  const {fuelBedDepthMeters, surfaceAreaToVolumePerMeter, moistureOfExtinction} = settings;
  validateFiniteNumber(
    id,
    'fuelBedDepthMeters',
    fuelBedDepthMeters,
    MINIMUM_BED_DEPTH_METERS,
    MAXIMUM_BED_DEPTH_METERS
  );
  validateFiniteNumber(
    id,
    'surfaceAreaToVolumePerMeter',
    surfaceAreaToVolumePerMeter,
    MINIMUM_SURFACE_AREA_TO_VOLUME_PER_METER,
    MAXIMUM_SURFACE_AREA_TO_VOLUME_PER_METER
  );
  validateFiniteNumber(
    id,
    'moistureOfExtinction',
    moistureOfExtinction,
    MINIMUM_MOISTURE_OF_EXTINCTION,
    MAXIMUM_MOISTURE_OF_EXTINCTION
  );
  target[0] = fuelBedDepthMeters;
  target[1] = surfaceAreaToVolumePerMeter;
  target[2] = moistureOfExtinction;
  return target;
}
