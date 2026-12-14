// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterDailyExtraterrestrialRadiationOutput = RasterCellOutput<
  'extraterrestrialRadiation' | 'daylightHours'
>;
export type GPURasterDailyExtraterrestrialRadiationProps = RasterCellProps<
  'latitudeDegrees' | 'dayOfYear',
  GPURasterDailyExtraterrestrialRadiationOutput
>;

/**
 * Horizontal daily extraterrestrial radiation (MJ/m²/day) and daylight (hours).
 * FAO-56 equations 21–25 and 34. Inputs are already geographic degrees north and
 * local ordinal day (1–366). Neither is inferred from a grid or timestamp.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterDailyExtraterrestrialRadiation
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterDailyExtraterrestrialRadiationProps) {
    super(props, {
      operation: 'GPURasterDailyExtraterrestrialRadiation',
      id: 'raster-daily-extraterrestrial-radiation',
      inputs: ['latitudeDegrees', 'dayOfYear'],
      outputs: ['extraterrestrialRadiation', 'daylightHours'],
      body: /* wgsl */ `
        if (abs(latitudeDegrees) > 90.0 ||
            dayOfYear < 1.0 || dayOfYear > 366.0 || floor(dayOfYear) != dayOfYear) {
          return vec2f(getNaN());
        }

        let pi = 3.141592653589793;
        let latitude = latitudeDegrees * (pi / 180.0);
        let orbitalAngle = dayOfYear * (2.0 * pi / 365.0);
        let inverseDistance = 1.0 + 0.033 * cos(orbitalAngle);
        let declination = 0.409 * sin(orbitalAngle - 1.39);
        // Solar elevation sine is offset + amplitude * cos(hour angle).
        // Branch before dividing so the poles need no tangent or epsilon.
        let offset = sin(latitude) * sin(declination);
        let amplitude = max(0.0, cos(latitude) * cos(declination));
        if (offset <= -amplitude) {
          return vec2f(0.0);
        }
        let dailyFactor = (1440.0 / pi) * 0.0820 * inverseDistance;
        if (offset >= amplitude) {
          return vec2f(dailyFactor * pi * offset, 24.0);
        }
        let sunset = acos(clamp(-offset / amplitude, -1.0, 1.0));
        let integral = sunset * offset + amplitude * sin(sunset);
        return vec2f(dailyFactor * max(0.0, integral), min(24.0, (24.0 / pi) * sunset));
      `
    });
  }
}
