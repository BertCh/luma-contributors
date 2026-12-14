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

export type GPURasterGrainSettlingOutput = RasterCellOutput<
  'dimensionlessDiameter' | 'settlingVelocity'
>;
export type GPURasterGrainSettlingProps = RasterCellProps<
  'grainDiameter' | 'sedimentDensity' | 'waterDensity' | 'kinematicViscosity',
  GPURasterGrainSettlingOutput
>;

/**
 * Computes dimensionless grain size and Soulsby settling velocity (m/s) for an isolated
 * noncohesive grain. Supply diameter (m), both densities (kg/m³) and viscosity (m²/s).
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterGrainSettling extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterGrainSettlingProps) {
    super(props, {
      operation: 'GPURasterGrainSettling',
      id: 'raster-grain-settling',
      inputs: ['grainDiameter', 'sedimentDensity', 'waterDensity', 'kinematicViscosity'],
      outputs: ['dimensionlessDiameter', 'settlingVelocity'],
      helpers: RIVER_GRAVITY_WGSL,
      body: /* wgsl */ `
        if (grainDiameter <= 0.0 || waterDensity <= 0.0 ||
            sedimentDensity <= waterDensity || kinematicViscosity <= 0.0) {
          return vec2f(getNaN());
        }
        let reducedGravity = RIVER_GRAVITY * ((sedimentDensity - waterDensity) / waterDensity);
        let sizeOverViscosity = grainDiameter / kinematicViscosity;
        let diameterCubed = reducedGravity * grainDiameter * sizeOverViscosity * sizeOverViscosity;
        if (diameterCubed <= 0.0 || !isFiniteValue(diameterCubed)) {
          return vec2f(getNaN());
        }
        let term = 1.049 * diameterCubed;
        // Rationalize sqrt(10.36² + term) - 10.36 to retain small settling speeds.
        let fallSpeed = (term / (sqrt(10.36 * 10.36 + term) + 10.36)) / sizeOverViscosity;
        if (fallSpeed <= 0.0) {
          return vec2f(getNaN());
        }
        return vec2f(pow(diameterCubed, 1.0 / 3.0), fallSpeed);
      `
    });
  }
}
