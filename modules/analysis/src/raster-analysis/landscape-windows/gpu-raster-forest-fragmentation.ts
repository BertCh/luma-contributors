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

export type GPURasterForestFragmentationOutput = {
  /** Fraction of observed cells that are forest. */
  forestDensity: GPUGraphDataView<'float32'>;
  /** Share of forest-touching cardinal pairs with two forest endpoints. */
  forestConnectivity: GPUGraphDataView<'float32'>;
  /** 1 patch, 2 transitional, 3 edge, 4 perforated, 5 undetermined, 6 interior. Missing is 0xffffffff. */
  fragmentationClass: GPUGraphDataView<'uint32'>;
  /** Zero if the center or window is unusable. Both float metrics are then NaN. */
  validity: GPUGraphDataView<'uint32'>;
};

export type GPURasterForestFragmentationProps = LandscapeWindowProps<
  'forest',
  GPURasterForestFragmentationOutput
>;

/**
 * Riitters fragmentation classes for binary forest (1) and background (0).
 * The center must be forest. At least one observed cardinal pair anywhere in the
 * window must touch forest, even if the center itself has no observed neighbors.
 * Compile-time: grid, radius, band metadata and bindings. Per-frame: values and validity.
 */
export class GPURasterForestFragmentation
  extends LandscapeWindowKernel
  implements GPUCommandNodeProducer, GPURasterHaloStage
{
  constructor(props: GPURasterForestFragmentationProps) {
    super(props, {
      id: 'raster-forest-fragmentation',
      operation: 'GPURasterForestFragmentation',
      inputs: ['forest'],
      outputs: ['forestDensity', 'forestConnectivity', 'fragmentationClass'],
      missingCategory: true,
      evaluate: /* wgsl */ `
  if (read_forest(center) != 1u) { return missingResult(); }
  var forestCount = 0u;
  var observedCount = 0u;
  var touchingPairs = 0u;
  var forestPairs = 0u;
  ${scanBinaryRows(
    'read_forest',
    /* wgsl */ `
    observedCount += countOneBits(observed);
    forestCount += countOneBits(occupied);
    // Count once, at each pair's left or lower endpoint.
    let rightObserved = observed >> 1u;
    let rightOccupied = occupied >> 1u;
    touchingPairs += countOneBits(observed & rightObserved & (occupied | rightOccupied))
                   + countOneBits(observed & previousObserved & (occupied | previousOccupied));
    forestPairs += countOneBits(occupied & rightOccupied)
                 + countOneBits(occupied & previousOccupied);
  `
  )}
  if (touchingPairs == 0u) { return missingResult(); }
  // Compare ratios before rounding. At the radius cap the largest product is 289 * 544.
  var category = 5u;
  if (forestCount == observedCount) { category = 6u; }
  else if (5u * forestCount < 2u * observedCount) { category = 1u; }
  else if (5u * forestCount < 3u * observedCount) { category = 2u; }
  else if (forestCount * touchingPairs < forestPairs * observedCount) { category = 3u; }
  else if (forestCount * touchingPairs > forestPairs * observedCount) { category = 4u; }
  return WindowResult(f32(forestCount) / f32(observedCount),
                      f32(forestPairs) / f32(touchingPairs), category, 1u);`
    });
  }
}
