// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {RIVER_GRAVITY_WGSL} from './river-hydraulics-wgsl';

export type GPURasterOpenChannelFlowOutput = RasterCellOutput<
  'unitDischarge' | 'froudeNumber' | 'specificEnergy'
>;
export type GPURasterOpenChannelFlowProps = RasterCellProps<
  'depth' | 'speed',
  GPURasterOpenChannelFlowOutput
>;

/**
 * Computes discharge magnitude per unit width (m²/s), Froude number and specific energy
 * above the bed (m) for wet rectangular flow. Inputs are depth (m) and mean speed (m/s).
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterOpenChannelFlow extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterOpenChannelFlowProps) {
    super(props, {
      operation: 'GPURasterOpenChannelFlow',
      id: 'raster-open-channel-flow',
      inputs: ['depth', 'speed'],
      outputs: ['unitDischarge', 'froudeNumber', 'specificEnergy'],
      helpers: RIVER_GRAVITY_WGSL,
      body: /* wgsl */ `
        if (depth <= 0.0 || speed < 0.0) {
          return vec3f(getNaN());
        }
        let froude = speed / (sqrt(RIVER_GRAVITY) * sqrt(depth));
        let energy = depth + (speed / (2.0 * RIVER_GRAVITY)) * speed;
        return vec3f(depth * speed, froude, energy);
      `
    });
  }
}
