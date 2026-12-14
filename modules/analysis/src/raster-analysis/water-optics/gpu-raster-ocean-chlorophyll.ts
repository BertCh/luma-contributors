// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Near-surface chlorophyll-a concentration in mg/m³. */
export type GPURasterOceanChlorophyllOutput = RasterCellOutput<'chlorophyll'>;

/** Positive remote sensing reflectances (sr⁻¹) at 443, 488 and 547 nm. */
export type GPURasterOceanChlorophyllProps = RasterCellProps<
  'reflectance443' | 'reflectance488' | 'reflectance547',
  GPURasterOceanChlorophyllOutput
>;

/**
 * Evaluates the MODIS-Aqua OC3M-547 empirical band-ratio model for chlorophyll-a. It assumes
 * optically deep water and excludes the separate color-index blend.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterOceanChlorophyll extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterOceanChlorophyllProps) {
    super(props, {
      operation: 'GPURasterOceanChlorophyll',
      id: 'raster-ocean-chlorophyll',
      inputs: ['reflectance443', 'reflectance488', 'reflectance547'],
      outputs: ['chlorophyll'],
      body: /* wgsl */ `
        if (reflectance443 <= 0.0 || reflectance488 <= 0.0 || reflectance547 <= 0.0) {
          return getNaN();
        }
        let ratio = max(reflectance443, reflectance488) / reflectance547;
        if (ratio <= 0.0 || !isFiniteValue(ratio)) { return getNaN(); }
        let logRatio = log(ratio) / log(10.0);
        let exponent = 0.2424 + logRatio * (-2.7423 + logRatio *
          (1.8017 + logRatio * (0.0015 - 1.2280 * logRatio)));
        let concentration = pow(10.0, exponent);
        if (concentration <= 0.0) { return getNaN(); }
        return concentration;
      `
    });
  }
}
