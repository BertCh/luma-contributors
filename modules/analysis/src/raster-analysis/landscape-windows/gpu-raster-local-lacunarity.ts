// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterHaloStage} from '@luma.gl/graph/gpu-raster';
import {
  LandscapeWindowKernel,
  type LandscapeWindowProps,
  scanBinaryRows
} from './landscape-window-kernel';

export type GPURasterLocalLacunarityOutput = {
  /** Mean squared mass divided by squared mean mass. Zero total mass leaves this undefined. */
  lacunarity: GPUGraphDataView<'float32'>;
  /** Mean number of foreground cells per complete 2×2 box, when lacunarity is defined. */
  meanMass: GPUGraphDataView<'float32'>;
  /** Complete boxes used. Zero for invalid results, including all-empty windows. */
  boxCount: GPUGraphDataView<'uint32'>;
  /** Zero if the center or window is unusable. Both float metrics are then NaN. */
  validity: GPUGraphDataView<'uint32'>;
};

export type GPURasterLocalLacunarityProps = LandscapeWindowProps<
  'foreground',
  GPURasterLocalLacunarityOutput
>;

/**
 * Plotnick gliding-box lacunarity within each window of a binary foreground raster.
 * Slides a 2×2 box one cell at a time, retaining empty boxes and omitting incomplete ones.
 * Compile-time: grid, radius, band metadata and bindings. Per-frame: values and validity.
 */
export class GPURasterLocalLacunarity
  extends LandscapeWindowKernel
  implements GPUCommandNodeProducer, GPURasterHaloStage
{
  constructor(props: GPURasterLocalLacunarityProps) {
    super(props, {
      id: 'raster-local-lacunarity',
      operation: 'GPURasterLocalLacunarity',
      inputs: ['foreground'],
      outputs: ['lacunarity', 'meanMass', 'boxCount'],
      evaluate: /* wgsl */ `
  if (read_foreground(center) == MISSING) { return missingResult(); }
  var boxes = 0u;
  var mass = 0u;
  var squaredMass = 0u;
  ${scanBinaryRows(
    'read_foreground',
    /* wgsl */ `
    let completeColumns = previousObserved & observed;
    let complete = completeColumns & (completeColumns >> 1u);
    let upperLeft = previousOccupied & complete;
    let upperRight = (previousOccupied >> 1u) & complete;
    let lowerLeft = occupied & complete;
    let lowerRight = (occupied >> 1u) & complete;
    let rowMass = countOneBits(upperLeft) + countOneBits(upperRight)
                + countOneBits(lowerLeft) + countOneBits(lowerRight);
    // For four binary cells, m² = m + twice the six pairwise products.
    let pairs = countOneBits(upperLeft & upperRight) + countOneBits(lowerLeft & lowerRight)
              + countOneBits(upperLeft & lowerLeft) + countOneBits(upperRight & lowerRight)
              + countOneBits(upperLeft & lowerRight) + countOneBits(upperRight & lowerLeft);
    boxes += countOneBits(complete);
    mass += rowMass;
    squaredMass += rowMass + 2u * pairs;
  `
  )}
  if (mass == 0u) { return missingResult(); }
  return WindowResult(f32(boxes * squaredMass) / f32(mass * mass), f32(mass) / f32(boxes), boxes, 1u);`
    });
  }
}
