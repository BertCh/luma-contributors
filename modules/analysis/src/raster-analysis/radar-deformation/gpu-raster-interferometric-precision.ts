// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {PHASE_DISTANCE_WGSL} from './radar-deformation-wgsl';

export type GPURasterInterferometricPrecisionOutput = RasterCellOutput<
  'phaseStandardDeviation' | 'displacementStandardDeviation'
>;
export type GPURasterInterferometricPrecisionProps = RasterCellProps<
  'magnitude' | 'independentLooks' | 'wavelength',
  GPURasterInterferometricPrecisionOutput
>;

/**
 * Coherence-based phase (radians) and line-of-sight (metres) standard deviation
 * estimates from the Cramér–Rao bound in ESA TM-19 part C, equation 1.18.
 * Requires effective independent looks > 4 and wavelength in metres.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterInterferometricPrecision
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterInterferometricPrecisionProps) {
    super(props, {
      operation: 'GPURasterInterferometricPrecision',
      id: 'raster-interferometric-precision',
      inputs: ['magnitude', 'independentLooks', 'wavelength'],
      outputs: ['phaseStandardDeviation', 'displacementStandardDeviation'],
      helpers: PHASE_DISTANCE_WGSL,
      body: /* wgsl */ `
        if (magnitude <= 0.0 || magnitude > 1.0 || independentLooks <= 4.0 ||
            wavelength <= 0.0) {
          return vec2f(getNaN());
        }
        // Factor the difference of squares near perfect coherence and avoid
        // squaring a small coherence magnitude in the denominator.
        let decorrelation = (1.0 - magnitude) * (1.0 + magnitude);
        let phaseDeviation = sqrt(0.5 * decorrelation) / sqrt(independentLooks) / magnitude;
        return vec2f(phaseDeviation, phaseDistance(phaseDeviation, wavelength));
      `
    });
  }
}
