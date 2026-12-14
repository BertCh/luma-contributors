// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {
  DAILY_ELEVATION_WGSL,
  DAILY_TEMPERATURE_WGSL,
  SATURATION_VAPOR_PRESSURE_WGSL
} from './weather-wgsl';

export type GPURasterPenmanMonteithOutput = RasterCellOutput<'referenceEvapotranspiration'>;
export type GPURasterPenmanMonteithProps = RasterCellProps<
  | 'minimumTemperature'
  | 'maximumTemperature'
  | 'vaporPressureDeficit'
  | 'netRadiation'
  | 'windSpeedAtTwoMeters'
  | 'elevation',
  GPURasterPenmanMonteithOutput
>;

/**
 * Daily FAO-56 Penman–Monteith reference grass evapotranspiration (mm/day).
 * Equation 6 with zero daily ground heat flux and a 0.5 m/s wind floor.
 * Inputs use °C, kPa, MJ/m²/day, m/s and metres above sea level.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterPenmanMonteith extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterPenmanMonteithProps) {
    super(props, {
      operation: 'GPURasterPenmanMonteith',
      id: 'raster-penman-monteith',
      inputs: [
        'minimumTemperature',
        'maximumTemperature',
        'vaporPressureDeficit',
        'netRadiation',
        'windSpeedAtTwoMeters',
        'elevation'
      ],
      outputs: ['referenceEvapotranspiration'],
      helpers: DAILY_TEMPERATURE_WGSL + DAILY_ELEVATION_WGSL + SATURATION_VAPOR_PRESSURE_WGSL,
      body: /* wgsl */ `
        if (!validDailyTemperatures(minimumTemperature, maximumTemperature) ||
            !validLandElevation(elevation) || vaporPressureDeficit < 0.0 ||
            windSpeedAtTwoMeters < 0.0) {
          return getNaN();
        }

        let meanTemperature = 0.5 * (minimumTemperature + maximumTemperature);
        let temperatureTerm = meanTemperature + 237.3;
        let slope = 4098.0 * saturationVaporPressure(meanTemperature) /
                    (temperatureTerm * temperatureTerm);
        let pressure = 101.3 * pow((293.0 - 0.0065 * elevation) / 293.0, 5.26);
        let psychrometricConstant = 0.000665 * pressure;
        let wind = max(0.5, windSpeedAtTwoMeters);
        let radiationTerm = 0.408 * slope * netRadiation;
        let aerodynamicTerm = psychrometricConstant * (900.0 / (meanTemperature + 273.0)) *
                              wind * vaporPressureDeficit;
        let denominator = slope + psychrometricConstant * (1.0 + 0.34 * wind);
        return (radiationTerm + aerodynamicTerm) / denominator;
      `
    });
  }
}
