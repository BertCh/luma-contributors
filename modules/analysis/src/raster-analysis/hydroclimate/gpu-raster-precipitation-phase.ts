// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterPrecipitationPhaseOutput = RasterCellOutput<'snowfall' | 'rainfall'>;
export type GPURasterPrecipitationPhaseProps = RasterCellProps<
  'precipitation' | 'temperature' | 'snowThreshold' | 'rainThreshold',
  GPURasterPrecipitationPhaseOutput
>;

/**
 * Partitions precipitation (mm water equivalent) by linear interpolation between the all-snow
 * and all-rain temperatures (°C). Requires strictly increasing thresholds.
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterPrecipitationPhase
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterPrecipitationPhaseProps) {
    super(props, {
      operation: 'GPURasterPrecipitationPhase',
      id: 'raster-precipitation-phase',
      inputs: ['precipitation', 'temperature', 'snowThreshold', 'rainThreshold'],
      outputs: ['snowfall', 'rainfall'],
      body: /* wgsl */ `
        if (precipitation < 0.0 || snowThreshold >= rainThreshold) {
          return vec2f(getNaN());
        }
        if (temperature <= snowThreshold) {
          return vec2f(precipitation, 0.0);
        }
        if (temperature >= rainThreshold) {
          return vec2f(0.0, precipitation);
        }
        let snowFraction = (rainThreshold - temperature) / (rainThreshold - snowThreshold);
        let solid = precipitation * clamp(snowFraction, 0.0, 1.0);
        return vec2f(solid, precipitation - solid);
      `
    });
  }
}
