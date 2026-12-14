// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Band-equivalent blackbody temperature in kelvin. */
export type GPURasterBrightnessTemperatureOutput = RasterCellOutput<'temperatureKelvin'>;

/** Radiance and Landsat K1 in W m⁻² sr⁻¹ μm⁻¹, K2 in kelvin. */
export type GPURasterBrightnessTemperatureProps = RasterCellProps<
  'radiance' | 'thermalConstant1' | 'thermalConstant2',
  GPURasterBrightnessTemperatureOutput
>;

/**
 * Inverts the Landsat band calibration. Sensor radiance gives top-of-atmosphere brightness
 * temperature. Corrected blackbody radiance gives a surface temperature estimate.
 * Compile-time grid, band metadata and bindings. Per-frame radiance, constants and validity.
 */
export class GPURasterBrightnessTemperature
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterBrightnessTemperatureProps) {
    super(props, {
      operation: 'GPURasterBrightnessTemperature',
      id: 'raster-brightness-temperature',
      inputs: ['radiance', 'thermalConstant1', 'thermalConstant2'],
      outputs: ['temperatureKelvin'],
      body: /* wgsl */ `
        if (radiance <= 0.0 || thermalConstant1 <= 0.0 || thermalConstant2 <= 0.0) {
          return getNaN();
        }
        let denominator = log(1.0 + thermalConstant1 / radiance);
        if (denominator <= 0.0) { return getNaN(); }
        let temperature = thermalConstant2 / denominator;
        if (temperature <= 0.0) { return getNaN(); }
        return temperature;
      `
    });
  }
}
