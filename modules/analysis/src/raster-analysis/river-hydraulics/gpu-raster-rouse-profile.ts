// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterRouseProfileOutput = RasterCellOutput<'rouseNumber' | 'concentrationRatio'>;
export type GPURasterRouseProfileProps = RasterCellProps<
  'depth' | 'shearVelocity' | 'settlingVelocity' | 'referenceHeight' | 'sampleHeight',
  GPURasterRouseProfileOutput
>;

/**
 * Rouse number and equilibrium suspended concentration relative to a near-bed sample.
 * Depth and heights above the bed are in metres, both velocities in m/s. Assumes unit
 * turbulent Schmidt number and von Kármán constant 0.4.
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterRouseProfile extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterRouseProfileProps) {
    super(props, {
      operation: 'GPURasterRouseProfile',
      id: 'raster-rouse-profile',
      inputs: ['depth', 'shearVelocity', 'settlingVelocity', 'referenceHeight', 'sampleHeight'],
      outputs: ['rouseNumber', 'concentrationRatio'],
      body: /* wgsl */ `
        if (shearVelocity <= 0.0 || settlingVelocity <= 0.0 ||
            referenceHeight <= 0.0 || sampleHeight < referenceHeight || sampleHeight >= depth) {
          return vec2f(getNaN());
        }
        let rouse = settlingVelocity / (0.4 * shearVelocity);
        if (rouse <= 0.0 || !isFiniteValue(rouse)) {
          return vec2f(getNaN());
        }
        // Each ratio is in (0, 1]. Avoid forming products of large dimensional heights.
        let relativeHeight = (referenceHeight / sampleHeight) *
                             ((depth - sampleHeight) / (depth - referenceHeight));
        if (relativeHeight <= 0.0) {
          return vec2f(getNaN());
        }
        return vec2f(rouse, pow(relativeHeight, rouse));
      `
    });
  }
}
