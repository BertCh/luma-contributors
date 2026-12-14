// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {DAILY_TEMPERATURE_WGSL} from './weather-wgsl';

export type GPURasterDailyNetRadiationOutput = RasterCellOutput<
  'netRadiation' | 'netLongwaveRadiation'
>;
export type GPURasterDailyNetRadiationProps = RasterCellProps<
  | 'minimumTemperature'
  | 'maximumTemperature'
  | 'actualVaporPressure'
  | 'solarRadiation'
  | 'clearSkyRadiation',
  GPURasterDailyNetRadiationOutput
>;

/**
 * Daily net radiation and net outgoing longwave radiation over reference grass.
 * FAO-56 equations 38–40. Temperatures are °C, pressure kPa and all fluxes MJ/m²/day.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterDailyNetRadiation extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterDailyNetRadiationProps) {
    super(props, {
      operation: 'GPURasterDailyNetRadiation',
      id: 'raster-daily-net-radiation',
      inputs: [
        'minimumTemperature',
        'maximumTemperature',
        'actualVaporPressure',
        'solarRadiation',
        'clearSkyRadiation'
      ],
      outputs: ['netRadiation', 'netLongwaveRadiation'],
      helpers: DAILY_TEMPERATURE_WGSL,
      body: /* wgsl */ `
        if (!validDailyTemperatures(minimumTemperature, maximumTemperature) ||
            actualVaporPressure < 0.0 || solarRadiation < 0.0 || clearSkyRadiation <= 0.0) {
          return vec2f(getNaN());
        }

        let coldKelvin = minimumTemperature + 273.16;
        let warmKelvin = maximumTemperature + 273.16;
        let coldSquared = coldKelvin * coldKelvin;
        let warmSquared = warmKelvin * warmKelvin;
        let emission = 4.903e-9 * 0.5 * (coldSquared * coldSquared + warmSquared * warmSquared);
        let relativeRadiation = min(solarRadiation, clearSkyRadiation) / clearSkyRadiation;
        let humidityFactor = 0.34 - 0.14 * sqrt(actualVaporPressure);
        let cloudFactor = 1.35 * relativeRadiation - 0.35;
        let longwave = emission * humidityFactor * cloudFactor;
        return vec2f(0.77 * solarRadiation - longwave, longwave);
      `
    });
  }
}
