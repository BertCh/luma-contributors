// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {PHASE_DISTANCE_WGSL, PHASE_SUM_WGSL} from './radar-deformation-wgsl';

export type GPURasterPhaseDisplacementOutput = RasterCellOutput<'lineOfSightDisplacement'>;
export type GPURasterPhaseDisplacementProps = RasterCellProps<
  'unwrappedPhase' | 'referencePhase' | 'modeledPhase' | 'wavelength',
  GPURasterPhaseDisplacementOutput
>;

/**
 * Remove a reference phase and a caller-modeled differential phase (all radians).
 * Positive residual phase denotes increasing range. Positive line-of-sight
 * displacement is toward the sensor. Wavelength and output are in metres.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterPhaseDisplacement extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterPhaseDisplacementProps) {
    super(props, {
      operation: 'GPURasterPhaseDisplacement',
      id: 'raster-phase-displacement',
      inputs: ['unwrappedPhase', 'referencePhase', 'modeledPhase', 'wavelength'],
      outputs: ['lineOfSightDisplacement'],
      helpers: PHASE_DISTANCE_WGSL + PHASE_SUM_WGSL,
      body: /* wgsl */ `
        if (wavelength <= 0.0) {
          return getNaN();
        }
        let residual = sumPhases(unwrappedPhase, -referencePhase, -modeledPhase);
        return -phaseDistance(residual, wavelength);
      `
    });
  }
}
