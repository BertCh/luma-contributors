// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Signed spectral feature for benthic classification. */
export type GPURasterDepthInvariantIndexOutput = RasterCellOutput<'depthInvariantIndex'>;

/** Two visible bands, corresponding deep-water baselines and positive attenuation ratio. */
export type GPURasterDepthInvariantIndexProps = RasterCellProps<
  | 'firstReflectance'
  | 'secondReflectance'
  | 'firstDeepWater'
  | 'secondDeepWater'
  | 'attenuationRatio',
  GPURasterDepthInvariantIndexOutput
>;

/**
 * Computes the Lyzenga depth-invariant index for a pair of bands under spatially consistent
 * attenuation. Both bands must be brighter than their own deep-water baselines.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterDepthInvariantIndex
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterDepthInvariantIndexProps) {
    super(props, {
      operation: 'GPURasterDepthInvariantIndex',
      id: 'raster-depth-invariant-index',
      inputs: [
        'firstReflectance',
        'secondReflectance',
        'firstDeepWater',
        'secondDeepWater',
        'attenuationRatio'
      ],
      outputs: ['depthInvariantIndex'],
      body: /* wgsl */ `
        if (firstDeepWater < 0.0 || secondDeepWater < 0.0 || attenuationRatio <= 0.0 ||
            firstReflectance <= firstDeepWater || secondReflectance <= secondDeepWater) {
          return getNaN();
        }
        return log(firstReflectance - firstDeepWater)
             - attenuationRatio * log(secondReflectance - secondDeepWater);
      `
    });
  }
}
