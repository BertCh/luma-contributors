// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Corrected visible reflectance, including negative residuals. */
export type GPURasterSunGlintCorrectionOutput = RasterCellOutput<'correctedReflectance'>;

/** Paired visible and NIR reflectances, deep-water reference minimum and fitted slope. */
export type GPURasterSunGlintCorrectionProps = RasterCellProps<
  'visible' | 'nearInfrared' | 'minimumNearInfrared' | 'regressionSlope',
  GPURasterSunGlintCorrectionOutput
>;

/**
 * Removes estimated sun glint from one visible band using the Hedley correction. Use only
 * where near-infrared water-leaving reflectance is negligible.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterSunGlintCorrection
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterSunGlintCorrectionProps) {
    super(props, {
      operation: 'GPURasterSunGlintCorrection',
      id: 'raster-sun-glint-correction',
      inputs: ['visible', 'nearInfrared', 'minimumNearInfrared', 'regressionSlope'],
      outputs: ['correctedReflectance'],
      body: /* wgsl */ `
        if (visible < 0.0 || nearInfrared < 0.0 || minimumNearInfrared < 0.0 ||
            regressionSlope < 0.0) {
          return getNaN();
        }
        return visible - regressionSlope * (nearInfrared - minimumNearInfrared);
      `
    });
  }
}
