// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Estimated turbidity in formazin nephelometric units (FNU). */
export type GPURasterWaterTurbidityOutput = RasterCellOutput<'turbidity'>;

/** Dimensionless water reflectance at 645 nm and 859 nm. */
export type GPURasterWaterTurbidityProps = RasterCellProps<
  'redReflectance' | 'nearInfraredReflectance',
  GPURasterWaterTurbidityOutput
>;

/**
 * Blends the red and near-infrared turbidity estimators of Dogliotti et al. using red
 * reflectance to select the regime.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterWaterTurbidity extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterWaterTurbidityProps) {
    super(props, {
      operation: 'GPURasterWaterTurbidity',
      id: 'raster-water-turbidity',
      inputs: ['redReflectance', 'nearInfraredReflectance'],
      outputs: ['turbidity'],
      body: /* wgsl */ `
        if (redReflectance < 0.0 || nearInfraredReflectance < 0.0) {
          return getNaN();
        }
        // Evaluate only active branches. The red-band pole lies in the NIR-only regime.
        var red = 0.0;
        if (redReflectance < 0.07) {
          red = 228.1 * redReflectance / (1.0 - redReflectance / 0.1641);
          if (redReflectance <= 0.05) { return red; }
        }
        if (nearInfraredReflectance >= 0.2112) {
          return getNaN();
        }
        // Subtract before dividing to preserve the remaining distance to saturation.
        let infrared = (3078.9 * 0.2112) * nearInfraredReflectance / (0.2112 - nearInfraredReflectance);
        if (redReflectance >= 0.07) {
          return infrared;
        }
        return mix(red, infrared, (redReflectance - 0.05) / 0.02);
      `
    });
  }
}
