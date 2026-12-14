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

export type GPURasterPlaneBedLoadOutput = RasterCellOutput<'dimensionlessBedLoad' | 'unitBedLoad'>;
export type GPURasterPlaneBedLoadProps = RasterCellProps<
  'shieldsParameter' | 'grainDiameter' | 'sedimentDensity' | 'waterDensity',
  GPURasterPlaneBedLoadOutput
>;

/**
 * Wong–Parker lower-regime plane-bed capacity for uniform gravel. Outputs the Einstein
 * bed-load number and solids volume transport per unit width (m²/s). Supply grain Shields
 * stress, diameter (m) and densities (kg/m³).
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterPlaneBedLoad extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterPlaneBedLoadProps) {
    super(props, {
      operation: 'GPURasterPlaneBedLoad',
      id: 'raster-plane-bed-load',
      inputs: ['shieldsParameter', 'grainDiameter', 'sedimentDensity', 'waterDensity'],
      outputs: ['dimensionlessBedLoad', 'unitBedLoad'],
      helpers: RIVER_GRAVITY_WGSL,
      body: /* wgsl */ `
        if (shieldsParameter < 0.0 || grainDiameter <= 0.0 ||
            waterDensity <= 0.0 || sedimentDensity <= waterDensity) {
          return vec2f(getNaN());
        }
        // The fitted threshold belongs to this transport law, independently of incipient motion.
        let excess = max(shieldsParameter - 0.0495, 0.0);
        if (excess == 0.0) {
          return vec2f(0.0);
        }
        let reducedGravity = RIVER_GRAVITY * ((sedimentDensity - waterDensity) / waterDensity);
        let bedLoad = 3.97 * excess * sqrt(excess);
        let volumeRate = bedLoad * grainDiameter * sqrt(reducedGravity * grainDiameter);
        return vec2f(bedLoad, volumeRate);
      `
    });
  }
}
