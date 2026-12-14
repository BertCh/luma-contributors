// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterHaloStage} from '@luma.gl/graph/gpu-raster';
import {LandscapeWindowKernel, type LandscapeWindowProps} from './landscape-window-kernel';

export type GPURasterMapDisagreementOutput = {
  /** Absolute difference in foreground shares. */
  quantity: GPUGraphDataView<'float32'>;
  /** Twice the smaller of the two off-diagonal shares. */
  allocation: GPUGraphDataView<'float32'>;
  /** Jointly observed cells, or zero for an invalid window. */
  sampleCount: GPUGraphDataView<'uint32'>;
  /** Zero if the center or window is unusable. Both float metrics are then NaN. */
  validity: GPUGraphDataView<'uint32'>;
};

export type GPURasterMapDisagreementProps = LandscapeWindowProps<
  'reference' | 'comparison',
  GPURasterMapDisagreementOutput
>;

/**
 * Pontius–Millones quantity and allocation disagreement between binary reference and
 * comparison maps. Uses only jointly observed cells, including the required center.
 * Compile-time: grid, radius, band metadata and bindings. Per-frame: values and validity.
 */
export class GPURasterMapDisagreement
  extends LandscapeWindowKernel
  implements GPUCommandNodeProducer, GPURasterHaloStage
{
  constructor(props: GPURasterMapDisagreementProps) {
    super(props, {
      id: 'raster-map-disagreement',
      operation: 'GPURasterMapDisagreement',
      inputs: ['reference', 'comparison'],
      outputs: ['quantity', 'allocation', 'sampleCount'],
      evaluate: /* wgsl */ `
  if (read_reference(center) == MISSING || read_comparison(center) == MISSING) { return missingResult(); }
  var omissions = 0u;
  var commissions = 0u;
  var observations = 0u;
  for (var row = 0u; row < extent.y; row++) {
    let rowStart = origin + row * GRID_WIDTH;
    for (var column = 0u; column < extent.x; column++) {
      let cell = rowStart + column;
      let actual = read_reference(cell);
      if (actual == MISSING) { continue; }
      let predicted = read_comparison(cell);
      if (predicted == MISSING) { continue; }
      if (actual > 1u || predicted > 1u) { return missingResult(); }
      omissions += select(0u, 1u, actual > predicted);
      commissions += select(0u, 1u, actual < predicted);
      observations++;
    }
  }
  let exchange = min(omissions, commissions);
  return WindowResult(f32(max(omissions, commissions) - exchange) / f32(observations),
                      f32(2u * exchange) / f32(observations), observations, 1u);`
    });
  }
}
