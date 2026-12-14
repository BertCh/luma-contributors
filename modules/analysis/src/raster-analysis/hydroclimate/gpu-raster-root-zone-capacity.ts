// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterRootZoneCapacityOutput = RasterCellOutput<
  'totalAvailableWater' | 'readilyAvailableWater'
>;
export type GPURasterRootZoneCapacityProps = RasterCellProps<
  'fieldCapacity' | 'wiltingPoint' | 'rootDepth' | 'depletionFraction',
  GPURasterRootZoneCapacityOutput
>;

/**
 * Computes total and readily available water (mm) from volumetric soil water fractions, root
 * depth (m) and a depletion fraction in [0, 1). FAO-56 equations 82–83.
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterRootZoneCapacity extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterRootZoneCapacityProps) {
    super(props, {
      operation: 'GPURasterRootZoneCapacity',
      id: 'raster-root-zone-capacity',
      inputs: ['fieldCapacity', 'wiltingPoint', 'rootDepth', 'depletionFraction'],
      outputs: ['totalAvailableWater', 'readilyAvailableWater'],
      body: /* wgsl */ `
        if (wiltingPoint < 0.0 || fieldCapacity <= wiltingPoint || fieldCapacity > 1.0 ||
            rootDepth <= 0.0 || depletionFraction < 0.0 || depletionFraction >= 1.0) {
          return vec2f(getNaN());
        }
        let total = 1000.0 * (fieldCapacity - wiltingPoint) * rootDepth;
        let readilyAvailable = depletionFraction * total;
        if (total <= 0.0 || readilyAvailable >= total) {
          return vec2f(getNaN());
        }
        return vec2f(total, readilyAvailable);
      `
    });
  }
}
