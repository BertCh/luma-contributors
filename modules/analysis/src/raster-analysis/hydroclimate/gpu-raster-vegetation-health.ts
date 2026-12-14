// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Vegetation health index (VHI) on [0, 100]. */
export type GPURasterVegetationHealthOutput = RasterCellOutput<'vegetationHealth'>;

/** Aligned VCI and TCI scores on [0, 100] and vegetation weight on [0, 1]. */
export type GPURasterVegetationHealthProps = RasterCellProps<
  'vegetationCondition' | 'temperatureCondition' | 'vegetationWeight',
  GPURasterVegetationHealthOutput
>;

/**
 * Combines moisture and thermal proxies. Each component must be valid even at endpoint weights.
 * Compile-time grid, band metadata and bindings. Per-frame scores, weights and validity.
 */
export class GPURasterVegetationHealth extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterVegetationHealthProps) {
    super(props, {
      operation: 'GPURasterVegetationHealth',
      id: 'raster-vegetation-health',
      inputs: ['vegetationCondition', 'temperatureCondition', 'vegetationWeight'],
      outputs: ['vegetationHealth'],
      body: /* wgsl */ `
        if (vegetationCondition < 0.0 || vegetationCondition > 100.0 ||
            temperatureCondition < 0.0 || temperatureCondition > 100.0 ||
            vegetationWeight < 0.0 || vegetationWeight > 1.0) {
          return getNaN();
        }
        let change = vegetationCondition - temperatureCondition;
        return clamp(temperatureCondition + vegetationWeight * change, 0.0, 100.0);
      `
    });
  }
}
