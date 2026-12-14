// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Temperature condition index (TCI) on [0, 100]. */
export type GPURasterTemperatureConditionOutput = RasterCellOutput<'temperatureCondition'>;

/** Smoothed brightness temperature and matching multi-year extrema for each cell and week. */
export type GPURasterTemperatureConditionProps = RasterCellProps<
  'brightnessTemperatureKelvin' | 'minimumTemperatureKelvin' | 'maximumTemperatureKelvin',
  GPURasterTemperatureConditionOutput
>;

/**
 * Measures thermal conditions relative to the warm extreme. Cooler observations score higher.
 * Compile-time grid, band metadata and bindings. Per-frame temperatures and validity.
 */
export class GPURasterTemperatureCondition
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterTemperatureConditionProps) {
    super(props, {
      operation: 'GPURasterTemperatureCondition',
      id: 'raster-temperature-condition',
      inputs: [
        'brightnessTemperatureKelvin',
        'minimumTemperatureKelvin',
        'maximumTemperatureKelvin'
      ],
      outputs: ['temperatureCondition'],
      body: /* wgsl */ `
        if (brightnessTemperatureKelvin <= 0.0 || minimumTemperatureKelvin <= 0.0 ||
            minimumTemperatureKelvin >= maximumTemperatureKelvin) {
          return getNaN();
        }
        if (brightnessTemperatureKelvin <= minimumTemperatureKelvin) { return 100.0; }
        if (brightnessTemperatureKelvin >= maximumTemperatureKelvin) { return 0.0; }
        let span = maximumTemperatureKelvin - minimumTemperatureKelvin;
        return 100.0 * ((maximumTemperatureKelvin - brightnessTemperatureKelvin) / span);
      `
    });
  }
}
