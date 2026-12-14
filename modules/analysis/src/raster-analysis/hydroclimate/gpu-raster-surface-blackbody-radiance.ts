// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

/** Equivalent blackbody radiance at the surface temperature, in W m⁻² sr⁻¹ μm⁻¹. */
export type GPURasterSurfaceBlackbodyRadianceOutput = RasterCellOutput<'blackbodyRadiance'>;

/** Supply matched thermal-band radiances, atmospheric transmittance and land emissivity. */
export type GPURasterSurfaceBlackbodyRadianceProps = RasterCellProps<
  | 'topOfAtmosphereRadiance'
  | 'upwellingRadiance'
  | 'downwellingRadiance'
  | 'transmittance'
  | 'emissivity',
  GPURasterSurfaceBlackbodyRadianceOutput
>;

/**
 * Inverts the single-channel radiative transfer equation, including reflected sky radiance.
 * Compile-time grid, band metadata and bindings. Per-frame radiances, fractions and validity.
 */
export class GPURasterSurfaceBlackbodyRadiance
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterSurfaceBlackbodyRadianceProps) {
    super(props, {
      operation: 'GPURasterSurfaceBlackbodyRadiance',
      id: 'raster-surface-blackbody-radiance',
      inputs: [
        'topOfAtmosphereRadiance',
        'upwellingRadiance',
        'downwellingRadiance',
        'transmittance',
        'emissivity'
      ],
      outputs: ['blackbodyRadiance'],
      body: /* wgsl */ `
        if (topOfAtmosphereRadiance <= upwellingRadiance || upwellingRadiance < 0.0 ||
            downwellingRadiance < 0.0 || transmittance <= 0.0 || transmittance > 1.0 ||
            emissivity <= 0.0 || emissivity > 1.0) {
          return getNaN();
        }
        let leavingSurface = (topOfAtmosphereRadiance - upwellingRadiance) / transmittance;
        let emitted = leavingSurface - (1.0 - emissivity) * downwellingRadiance;
        if (emitted <= 0.0) { return getNaN(); }
        return emitted / emissivity;
      `
    });
  }
}
