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

export type GPURasterHargreavesOutput = RasterCellOutput<'referenceEvapotranspiration'>;
export type GPURasterHargreavesProps = RasterCellProps<
  'minimumTemperature' | 'maximumTemperature' | 'extraterrestrialRadiation',
  GPURasterHargreavesOutput
>;

/**
 * Daily Hargreaves estimate of reference evapotranspiration (mm/day) from temperature
 * extrema (°C) and extraterrestrial radiation (MJ/m²/day). FAO-56 equation 52.
 * Compare against local Penman–Monteith estimates before using these coefficients.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterHargreaves extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterHargreavesProps) {
    super(props, {
      operation: 'GPURasterHargreaves',
      id: 'raster-hargreaves',
      inputs: ['minimumTemperature', 'maximumTemperature', 'extraterrestrialRadiation'],
      outputs: ['referenceEvapotranspiration'],
      helpers: DAILY_TEMPERATURE_WGSL,
      body: /* wgsl */ `
        if (!validDailyTemperatures(minimumTemperature, maximumTemperature) ||
            extraterrestrialRadiation < 0.0) {
          return getNaN();
        }

        let meanTemperature = 0.5 * (minimumTemperature + maximumTemperature);
        let temperatureRange = maximumTemperature - minimumTemperature;
        // Equation 52 takes radiation as equivalent evaporation in millimetres.
        let equivalentEvaporation = 0.408 * extraterrestrialRadiation;
        return 0.0023 * (meanTemperature + 17.8) * sqrt(temperatureRange) * equivalentEvaporation;
      `
    });
  }
}
