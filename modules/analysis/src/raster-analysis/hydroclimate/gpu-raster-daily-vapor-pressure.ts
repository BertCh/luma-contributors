// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {DAILY_TEMPERATURE_WGSL, SATURATION_VAPOR_PRESSURE_WGSL} from './weather-wgsl';

export type GPURasterDailyVaporPressureOutput = RasterCellOutput<
  'actualVaporPressure' | 'vaporPressureDeficit'
>;
export type GPURasterDailyVaporPressureProps = RasterCellProps<
  | 'minimumTemperature'
  | 'maximumTemperature'
  | 'minimumRelativeHumidity'
  | 'maximumRelativeHumidity',
  GPURasterDailyVaporPressureOutput
>;

/**
 * Daily actual vapor pressure and deficit in kPa, from paired air temperature (°C)
 * and relative humidity (%) extrema. FAO-56 equations 11, 12 and 17.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterDailyVaporPressure
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterDailyVaporPressureProps) {
    super(props, {
      operation: 'GPURasterDailyVaporPressure',
      id: 'raster-daily-vapor-pressure',
      inputs: [
        'minimumTemperature',
        'maximumTemperature',
        'minimumRelativeHumidity',
        'maximumRelativeHumidity'
      ],
      outputs: ['actualVaporPressure', 'vaporPressureDeficit'],
      helpers: DAILY_TEMPERATURE_WGSL + SATURATION_VAPOR_PRESSURE_WGSL,
      body: /* wgsl */ `
        if (!validDailyTemperatures(minimumTemperature, maximumTemperature) ||
            minimumRelativeHumidity < 0.0 || minimumRelativeHumidity > maximumRelativeHumidity ||
            maximumRelativeHumidity > 100.0) {
          return vec2f(getNaN());
        }

        // Relative humidity peaks at the temperature minimum in this estimator.
        let coldSaturation = saturationVaporPressure(minimumTemperature);
        let warmSaturation = saturationVaporPressure(maximumTemperature);
        let actual = 0.005 * (coldSaturation * maximumRelativeHumidity +
                              warmSaturation * minimumRelativeHumidity);
        // Weight the deficits directly to avoid subtracting two nearly equal means.
        let deficit = 0.005 * (coldSaturation * (100.0 - maximumRelativeHumidity) +
                               warmSaturation * (100.0 - minimumRelativeHumidity));
        return vec2f(actual, deficit);
      `
    });
  }
}
