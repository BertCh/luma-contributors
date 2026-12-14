// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterRootZoneBalanceOutput = RasterCellOutput<
  'depletion' | 'deepPercolation' | 'actualEvapotranspiration'
>;
export type GPURasterRootZoneBalanceProps = RasterCellProps<
  'totalAvailableWater' | 'previousDepletion' | 'wetting' | 'evapotranspirationDemand',
  GPURasterRootZoneBalanceOutput
>;

/**
 * Advances a daily root-zone water balance in mm. Wetting includes only water reaching the root
 * zone. Limits evapotranspiration to accessible water and drains excess after demand. FAO-56
 * equations 85–88.
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterRootZoneBalance extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterRootZoneBalanceProps) {
    super(props, {
      operation: 'GPURasterRootZoneBalance',
      id: 'raster-root-zone-balance',
      inputs: ['totalAvailableWater', 'previousDepletion', 'wetting', 'evapotranspirationDemand'],
      outputs: ['depletion', 'deepPercolation', 'actualEvapotranspiration'],
      body: /* wgsl */ `
        if (totalAvailableWater <= 0.0 || previousDepletion < 0.0 ||
            previousDepletion > totalAvailableWater || wetting < 0.0 ||
            evapotranspirationDemand < 0.0) {
          return vec3f(getNaN());
        }
        // Net flux first preserves a small deficit when capacity is large.
        if (wetting >= evapotranspirationDemand) {
          let recharge = wetting - evapotranspirationDemand;
          return vec3f(max(previousDepletion - recharge, 0.0),
                       max(recharge - previousDepletion, 0.0), evapotranspirationDemand);
        }
        let draw = evapotranspirationDemand - wetting;
        let available = totalAvailableWater - previousDepletion;
        if (draw >= available) {
          return vec3f(totalAvailableWater, 0.0, wetting + available);
        }
        return vec3f(previousDepletion + draw, 0.0, evapotranspirationDemand);
      `
    });
  }
}
