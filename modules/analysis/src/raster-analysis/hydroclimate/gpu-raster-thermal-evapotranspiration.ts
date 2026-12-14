// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** SSEBop fraction on [0, 1.05] and estimated water depth in the reference ET units. */
export type GPURasterThermalEvapotranspirationOutput = RasterCellOutput<
  'fraction' | 'actualEvapotranspiration'
>;

/** Supply land surface temperatures, matched thermal limits, reference ET and its scale factor. */
export type GPURasterThermalEvapotranspirationProps = RasterCellProps<
  | 'surfaceTemperatureKelvin'
  | 'hotTemperatureKelvin'
  | 'coldTemperatureKelvin'
  | 'referenceEvapotranspiration'
  | 'referenceCoefficient',
  GPURasterThermalEvapotranspirationOutput
>;

/**
 * Estimates actual ET from externally calibrated hot/dry and cold/wet limits (Senay et al. 2016).
 * Compile-time grid, band metadata and bindings. Per-frame temperatures, ET, coefficients and validity.
 */
export class GPURasterThermalEvapotranspiration
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterThermalEvapotranspirationProps) {
    super(props, {
      operation: 'GPURasterThermalEvapotranspiration',
      id: 'raster-thermal-evapotranspiration',
      inputs: [
        'surfaceTemperatureKelvin',
        'hotTemperatureKelvin',
        'coldTemperatureKelvin',
        'referenceEvapotranspiration',
        'referenceCoefficient'
      ],
      outputs: ['fraction', 'actualEvapotranspiration'],
      body: /* wgsl */ `
        if (surfaceTemperatureKelvin <= 0.0 || coldTemperatureKelvin <= 0.0 ||
            hotTemperatureKelvin <= coldTemperatureKelvin ||
            referenceEvapotranspiration < 0.0 || referenceCoefficient <= 0.0) {
          return vec2f(getNaN());
        }
        let span = hotTemperatureKelvin - coldTemperatureKelvin;
        let evaporationFraction = clamp((hotTemperatureKelvin - surfaceTemperatureKelvin) / span, 0.0, 1.05);
        return vec2f(evaporationFraction, evaporationFraction * referenceCoefficient * referenceEvapotranspiration);
      `
    });
  }
}
