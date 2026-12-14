// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterHaloStage} from '@luma.gl/graph/gpu-raster';
import {LandscapeWindowKernel, type LandscapeWindowProps} from './landscape-window-kernel';
import {LANDSCAPE_WINDOW_CLASS_COUNT} from './landscape-window-limits';

export type GPURasterLandscapeDiversityOutput = {
  /** Shannon diversity in natural logarithm units. */
  shannon: GPUGraphDataView<'float32'>;
  /** Simpson diversity, one minus the sum of squared class proportions. */
  simpson: GPUGraphDataView<'float32'>;
  /** Distinct observed labels, or zero for an invalid result. */
  richness: GPUGraphDataView<'uint32'>;
  /** Zero if the center or window is unusable. Both float metrics are then NaN. */
  validity: GPUGraphDataView<'uint32'>;
};

export type GPURasterLandscapeDiversityProps = LandscapeWindowProps<
  'landCover',
  GPURasterLandscapeDiversityOutput
>;

/**
 * Local composition of a categorical land-cover map with dense labels 0–15.
 * Missing neighbors are skipped. Any other out-of-range class invalidates the window.
 * Compile-time: grid, radius, band metadata and bindings. Per-frame: values and validity.
 */
export class GPURasterLandscapeDiversity
  extends LandscapeWindowKernel
  implements GPUCommandNodeProducer, GPURasterHaloStage
{
  constructor(props: GPURasterLandscapeDiversityProps) {
    super(props, {
      id: 'raster-landscape-diversity',
      operation: 'GPURasterLandscapeDiversity',
      inputs: ['landCover'],
      outputs: ['shannon', 'simpson', 'richness'],
      evaluate: /* wgsl */ `
  if (read_landCover(center) == MISSING) { return missingResult(); }
  var histogram: array<u32, ${LANDSCAPE_WINDOW_CLASS_COUNT}>;
  var observations = 0u;
  for (var row = 0u; row < extent.y; row++) {
    let rowStart = origin + row * GRID_WIDTH;
    for (var column = 0u; column < extent.x; column++) {
      let code = read_landCover(rowStart + column);
      if (code == MISSING) { continue; }
      if (code >= ${LANDSCAPE_WINDOW_CLASS_COUNT}u) { return missingResult(); }
      histogram[code]++;
      observations++;
    }
  }
  var richness = 0u;
  var entropy = 0.0;
  var sameClassPairs = 0u;
  for (var category = 0u; category < ${LANDSCAPE_WINDOW_CLASS_COUNT}u; category++) {
    let frequency = histogram[category];
    if (frequency == 0u) { continue; }
    richness++;
    let proportion = f32(frequency) / f32(observations);
    entropy -= proportion * log(proportion);
    sameClassPairs += frequency * frequency;
  }
  let allPairs = observations * observations;
  return WindowResult(entropy, f32(allPairs - sameClassPairs) / f32(allPairs), richness, 1u);`
    });
  }
}
