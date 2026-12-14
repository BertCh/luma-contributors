// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Diffuse attenuation at 490 nm (m⁻¹) and depth of 1% remaining 490 nm irradiance (m). */
export type GPURasterDiffuseAttenuationOutput = RasterCellOutput<
  'attenuation490' | 'onePercentDepth'
>;

/** Positive remote sensing reflectances (sr⁻¹) at 490 and 555 nm. */
export type GPURasterDiffuseAttenuationProps = RasterCellProps<
  'reflectance490' | 'reflectance555',
  GPURasterDiffuseAttenuationOutput
>;

/**
 * Estimates downwelling diffuse attenuation at 490 nm using the SeaWiFS polynomial. The light
 * depth assumes constant attenuation with depth.
 * Compile-time grid, metadata and bindings. Per-frame band values and validity masks.
 */
export class GPURasterDiffuseAttenuation
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterDiffuseAttenuationProps) {
    super(props, {
      operation: 'GPURasterDiffuseAttenuation',
      id: 'raster-diffuse-attenuation',
      inputs: ['reflectance490', 'reflectance555'],
      outputs: ['attenuation490', 'onePercentDepth'],
      body: /* wgsl */ `
        if (reflectance490 <= 0.0 || reflectance555 <= 0.0) {
          return vec2f(getNaN());
        }
        let ratio = reflectance490 / reflectance555;
        if (ratio <= 0.0 || !isFiniteValue(ratio)) { return vec2f(getNaN()); }
        let logRatio = log(ratio) / log(10.0);
        let exponent = -0.8515 + logRatio * (-1.8263 + logRatio *
          (1.8714 + logRatio * (-2.4414 - 1.0690 * logRatio)));
        let particleTerm = pow(10.0, exponent);
        if (particleTerm <= 0.0 || !isFiniteValue(particleTerm)) { return vec2f(getNaN()); }
        let attenuation = 0.0166 + particleTerm;
        return vec2f(attenuation, log(100.0) / attenuation);
      `
    });
  }
}
