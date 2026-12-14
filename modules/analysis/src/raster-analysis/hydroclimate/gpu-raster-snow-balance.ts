// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterSnowBalanceOutput = RasterCellOutput<'snowWaterEquivalent' | 'melt'>;
export type GPURasterSnowBalanceProps = RasterCellProps<
  'previousSnow' | 'snowfall' | 'temperature' | 'meltThreshold' | 'meltFactor',
  GPURasterSnowBalanceOutput
>;

/**
 * Adds snowfall to the previous snow water equivalent (mm), then applies one day of
 * temperature-index melt (°C, mm per °C day), limited to the available snow.
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterSnowBalance extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterSnowBalanceProps) {
    super(props, {
      operation: 'GPURasterSnowBalance',
      id: 'raster-snow-balance',
      inputs: ['previousSnow', 'snowfall', 'temperature', 'meltThreshold', 'meltFactor'],
      outputs: ['snowWaterEquivalent', 'melt'],
      body: /* wgsl */ `
        if (previousSnow < 0.0 || snowfall < 0.0 || meltFactor < 0.0) {
          return vec2f(getNaN());
        }
        let available = previousSnow + snowfall;
        let melted = min(available, meltFactor * max(temperature - meltThreshold, 0.0));
        return vec2f(available - melted, melted);
      `
    });
  }
}
