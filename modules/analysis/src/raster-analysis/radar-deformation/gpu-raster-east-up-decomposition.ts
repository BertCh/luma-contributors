// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';

export type GPURasterEastUpDecompositionOutput = RasterCellOutput<
  'eastDisplacement' | 'upDisplacement' | 'geometrySeparation'
>;
export type GPURasterEastUpDecompositionProps = RasterCellProps<
  | 'firstEastCoefficient'
  | 'firstAdjustedDisplacement'
  | 'secondEastCoefficient'
  | 'secondAdjustedDisplacement',
  GPURasterEastUpDecompositionOutput
>;

/**
 * Solve two GPURasterEastUpObservation equations for east and up in the same
 * displacement units. The normalized absolute determinant measures angular
 * separation. A separation below 0.01 rejects nearly parallel observation rows.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterEastUpDecomposition
  extends RasterCellKernel
  implements GPUCommandNodeProducer
{
  constructor(props: GPURasterEastUpDecompositionProps) {
    super(props, {
      operation: 'GPURasterEastUpDecomposition',
      id: 'raster-east-up-decomposition',
      inputs: [
        'firstEastCoefficient',
        'firstAdjustedDisplacement',
        'secondEastCoefficient',
        'secondAdjustedDisplacement'
      ],
      outputs: ['eastDisplacement', 'upDisplacement', 'geometrySeparation'],
      body: /* wgsl */ `
        // Each coefficient comes from a unit vector divided by an up
        // component of at least 0.01. Bound the norms before squaring.
        let maximumCoefficient = 100.0;
        if (abs(firstEastCoefficient) > maximumCoefficient ||
            abs(secondEastCoefficient) > maximumCoefficient) {
          return vec3f(getNaN());
        }
        let determinant = firstEastCoefficient - secondEastCoefficient;
        let firstNorm = length(vec2f(firstEastCoefficient, 1.0));
        let secondNorm = length(vec2f(secondEastCoefficient, 1.0));
        let separation = abs(determinant) / (firstNorm * secondNorm);
        let minimumSeparation = 0.01;
        if (separation < minimumSeparation) {
          return vec3f(getNaN());
        }
        let east = (firstAdjustedDisplacement - secondAdjustedDisplacement) / determinant;
        // Use the row less sensitive to rounding of the east estimate.
        var up = firstAdjustedDisplacement - firstEastCoefficient * east;
        if (abs(secondEastCoefficient) < abs(firstEastCoefficient)) {
          up = secondAdjustedDisplacement - secondEastCoefficient * east;
        }
        return vec3f(east, up, min(separation, 1.0));
      `
    });
  }
}
