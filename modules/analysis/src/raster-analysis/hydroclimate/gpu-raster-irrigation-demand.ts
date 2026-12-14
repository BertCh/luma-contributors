// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterIrrigationDemandOutput = RasterCellOutput<'netIrrigation' | 'grossIrrigation'>;
export type GPURasterIrrigationDemandProps = RasterCellProps<
  'depletion' | 'readilyAvailableWater' | 'efficiency',
  GPURasterIrrigationDemandOutput
>;

/**
 * Estimates the net and gross irrigation depths (mm) for a full refill when depletion reaches
 * readily available water. Efficiency is a fraction in (0, 1].
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterIrrigationDemand extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterIrrigationDemandProps) {
    super(props, {
      operation: 'GPURasterIrrigationDemand',
      id: 'raster-irrigation-demand',
      inputs: ['depletion', 'readilyAvailableWater', 'efficiency'],
      outputs: ['netIrrigation', 'grossIrrigation'],
      body: /* wgsl */ `
        if (depletion < 0.0 || readilyAvailableWater < 0.0 || efficiency <= 0.0 || efficiency > 1.0) {
          return vec2f(getNaN());
        }
        let refill = select(0.0, depletion, depletion >= readilyAvailableWater);
        return vec2f(refill, refill / efficiency);
      `
    });
  }
}
