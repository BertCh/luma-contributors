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

export type GPURasterManningBedShearOutput = RasterCellOutput<
  'frictionSlope' | 'shearVelocity' | 'bedShearStress'
>;
export type GPURasterManningBedShearProps = RasterCellProps<
  'depth' | 'speed' | 'roughness' | 'waterDensity',
  GPURasterManningBedShearOutput
>;

/**
 * Estimates unsigned friction slope, shear velocity (m/s) and total bed shear stress (Pa)
 * for wide channels. Inputs use depth (m), mean speed (m/s), Manning n (s/m^(1/3))
 * and water density (kg/m³). The selected roughness determines the included drag.
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterManningBedShear extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterManningBedShearProps) {
    super(props, {
      operation: 'GPURasterManningBedShear',
      id: 'raster-manning-bed-shear',
      inputs: ['depth', 'speed', 'roughness', 'waterDensity'],
      outputs: ['frictionSlope', 'shearVelocity', 'bedShearStress'],
      helpers: RIVER_GRAVITY_WGSL,
      body: /* wgsl */ `
        if (depth <= 0.0 || speed < 0.0 || roughness < 0.0 || waterDensity <= 0.0) {
          return vec3f(getNaN());
        }
        // Wide-channel hydraulic radius equals depth. Zero roughness disables drag.
        let scaledSpeed = roughness * speed;
        let drag = scaledSpeed * scaledSpeed / pow(depth, 1.0 / 3.0);
        let shearSquared = RIVER_GRAVITY * drag;
        return vec3f(drag / depth, sqrt(shearSquared), waterDensity * shearSquared);
      `
    });
  }
}
