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

export type GPURasterGrainMobilityOutput = RasterCellOutput<
  'shieldsParameter' | 'criticalShieldsParameter'
>;
export type GPURasterGrainMobilityProps = RasterCellProps<
  'dimensionlessDiameter' | 'grainDiameter' | 'sedimentDensity' | 'waterDensity' | 'bedShearStress',
  GPURasterGrainMobilityOutput
>;

/**
 * Compares Shields stress with the Soulsby–Whitehouse threshold of noncohesive grain motion.
 * Supply dimensionless size, diameter (m), both densities (kg/m³) and grain shear (Pa).
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterGrainMobility extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterGrainMobilityProps) {
    super(props, {
      operation: 'GPURasterGrainMobility',
      id: 'raster-grain-mobility',
      inputs: [
        'dimensionlessDiameter',
        'grainDiameter',
        'sedimentDensity',
        'waterDensity',
        'bedShearStress'
      ],
      outputs: ['shieldsParameter', 'criticalShieldsParameter'],
      helpers: RIVER_GRAVITY_WGSL,
      body: /* wgsl */ `
        if (dimensionlessDiameter <= 0.0 || grainDiameter <= 0.0 ||
            waterDensity <= 0.0 || sedimentDensity <= waterDensity || bedShearStress < 0.0) {
          return vec2f(getNaN());
        }
        let stressScale = (sedimentDensity - waterDensity) * RIVER_GRAVITY * grainDiameter;
        if (stressScale <= 0.0 || !isFiniteValue(stressScale)) {
          return vec2f(getNaN());
        }
        let critical = 0.3 / (1.0 + 1.2 * dimensionlessDiameter) +
                       0.055 * (1.0 - exp(-0.02 * dimensionlessDiameter));
        return vec2f(bedShearStress / stressScale, critical);
      `
    });
  }
}
