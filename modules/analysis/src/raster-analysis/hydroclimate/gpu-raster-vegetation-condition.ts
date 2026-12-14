// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Vegetation condition index (VCI) on [0, 100]. */
export type GPURasterVegetationConditionOutput = RasterCellOutput<'vegetationCondition'>;

/** Smoothed NDVI and matching multi-year extrema for each cell and week. */
export type GPURasterVegetationConditionProps = RasterCellProps<
  'ndvi' | 'minimumNdvi' | 'maximumNdvi',
  GPURasterVegetationConditionOutput
>;

/**
 * Locates NDVI in its climatological range, saturating observations beyond either endpoint.
 * Compile-time grid, band metadata and bindings. Per-frame NDVI, extrema and validity.
 */
export class GPURasterVegetationCondition
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterVegetationConditionProps) {
    super(props, {
      operation: 'GPURasterVegetationCondition',
      id: 'raster-vegetation-condition',
      inputs: ['ndvi', 'minimumNdvi', 'maximumNdvi'],
      outputs: ['vegetationCondition'],
      body: /* wgsl */ `
        if (abs(ndvi) > 1.0 || minimumNdvi < -1.0 || maximumNdvi > 1.0 ||
            minimumNdvi >= maximumNdvi) {
          return getNaN();
        }
        if (ndvi <= minimumNdvi) { return 0.0; }
        if (ndvi >= maximumNdvi) { return 100.0; }
        return 100.0 * ((ndvi - minimumNdvi) / (maximumNdvi - minimumNdvi));
      `
    });
  }
}
