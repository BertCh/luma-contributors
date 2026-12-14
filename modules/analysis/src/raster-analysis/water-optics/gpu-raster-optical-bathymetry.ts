// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Stumpf log ratio and signed fitted depth, in the units of the calibration. */
export type GPURasterOpticalBathymetryOutput = RasterCellOutput<'logRatio' | 'depth'>;

/** Blue and green deglinted reflectances and local fit coefficients. */
export type GPURasterOpticalBathymetryProps = RasterCellProps<
  'blue' | 'green' | 'logScale' | 'depthScale' | 'zeroDepthOffset',
  GPURasterOpticalBathymetryOutput
>;

/**
 * Applies the Stumpf ratio transform in optically shallow water. Both scaled reflectances must
 * exceed one to keep the logarithms positive.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterOpticalBathymetry extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterOpticalBathymetryProps) {
    super(props, {
      operation: 'GPURasterOpticalBathymetry',
      id: 'raster-optical-bathymetry',
      inputs: ['blue', 'green', 'logScale', 'depthScale', 'zeroDepthOffset'],
      outputs: ['logRatio', 'depth'],
      body: /* wgsl */ `
        if (blue <= 0.0 || green <= 0.0 || logScale <= 0.0 || depthScale <= 0.0) {
          return vec2f(getNaN());
        }
        let scaledBlue = logScale * blue;
        let scaledGreen = logScale * green;
        if (!isFiniteValue(scaledBlue) || !isFiniteValue(scaledGreen) ||
            scaledBlue <= 1.0 || scaledGreen <= 1.0) {
          return vec2f(getNaN());
        }
        let ratio = log(scaledBlue) / log(scaledGreen);
        return vec2f(ratio, depthScale * ratio - zeroDepthOffset);
      `
    });
  }
}
