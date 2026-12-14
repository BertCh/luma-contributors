// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterCropWaterStressOutput = RasterCellOutput<
  'stressCoefficient' | 'cropEvapotranspiration'
>;
export type GPURasterCropWaterStressProps = RasterCellProps<
  | 'totalAvailableWater'
  | 'readilyAvailableWater'
  | 'depletion'
  | 'cropCoefficient'
  | 'referenceEvapotranspiration',
  GPURasterCropWaterStressOutput
>;

/**
 * Reduces single-coefficient crop evapotranspiration (mm/day) according to root-zone depletion
 * (mm). FAO-56 equations 81 and 84.
 * Compile-time: id, grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterCropWaterStress extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterCropWaterStressProps) {
    super(props, {
      operation: 'GPURasterCropWaterStress',
      id: 'raster-crop-water-stress',
      inputs: [
        'totalAvailableWater',
        'readilyAvailableWater',
        'depletion',
        'cropCoefficient',
        'referenceEvapotranspiration'
      ],
      outputs: ['stressCoefficient', 'cropEvapotranspiration'],
      body: /* wgsl */ `
        if (readilyAvailableWater < 0.0 || readilyAvailableWater >= totalAvailableWater ||
            depletion < 0.0 || depletion > totalAvailableWater ||
            cropCoefficient < 0.0 || referenceEvapotranspiration < 0.0) {
          return vec2f(getNaN());
        }
        var stress = 1.0;
        if (depletion > readilyAvailableWater) {
          stress = (totalAvailableWater - depletion) / (totalAvailableWater - readilyAvailableWater);
        }
        return vec2f(stress, stress * cropCoefficient * referenceEvapotranspiration);
      `
    });
  }
}
