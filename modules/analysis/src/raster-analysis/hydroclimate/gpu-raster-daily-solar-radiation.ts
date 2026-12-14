// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {DAILY_ELEVATION_WGSL} from './weather-wgsl';

export type GPURasterDailySolarRadiationOutput = RasterCellOutput<
  'solarRadiation' | 'clearSkyRadiation'
>;
export type GPURasterDailySolarRadiationProps = RasterCellProps<
  'extraterrestrialRadiation' | 'daylightHours' | 'sunshineHours' | 'elevation',
  GPURasterDailySolarRadiationOutput
>;

/**
 * Daily incoming shortwave and clear-sky radiation (MJ/m²/day) from extraterrestrial
 * radiation (same units), daylight and sunshine in hours, and elevation in metres.
 * FAO-56 equations 35 and 37 using the default Angström coefficients.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterDailySolarRadiation
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterDailySolarRadiationProps) {
    super(props, {
      operation: 'GPURasterDailySolarRadiation',
      id: 'raster-daily-solar-radiation',
      inputs: ['extraterrestrialRadiation', 'daylightHours', 'sunshineHours', 'elevation'],
      outputs: ['solarRadiation', 'clearSkyRadiation'],
      helpers: DAILY_ELEVATION_WGSL,
      body: /* wgsl */ `
        if (extraterrestrialRadiation < 0.0 || sunshineHours < 0.0 ||
            sunshineHours > daylightHours || daylightHours > 24.0 ||
            !validLandElevation(elevation)) {
          return vec2f(getNaN());
        }
        if (daylightHours == 0.0) {
          // At polar night the sunshine fraction is undefined, but both fluxes are zero.
          if (extraterrestrialRadiation == 0.0) {
            return vec2f(0.0);
          }
          return vec2f(getNaN());
        }
        let sunshineFraction = sunshineHours / daylightHours;
        let solar = (0.25 + 0.50 * sunshineFraction) * extraterrestrialRadiation;
        let clearSky = (0.75 + 0.00002 * elevation) * extraterrestrialRadiation;
        return vec2f(solar, clearSky);
      `
    });
  }
}
