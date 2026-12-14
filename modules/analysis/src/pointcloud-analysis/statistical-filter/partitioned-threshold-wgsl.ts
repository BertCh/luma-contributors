// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';

/** The same caller-owned scalar words must be supplied to every partition for a frame. */
export type GPUPointCloudStatisticalFilterPartitionedThreshold = Readonly<{
  /** One packed float32 row from the merge. -1 denotes an empty or incomplete population. */
  threshold: GraphDataView<'float32'>;
  /** One packed uint32 row. One certifies all partitions' support. Zero suppresses all masks. */
  status: Readonly<Required<GPUCompletenessStatusPort>>;
}>;

// Unsigned IEEE-754 keys preserve order for nonnegative distances, including subnormals. Normalize
// negative zero so it also compares as zero. Signed, nonfinite, and missing distances are excluded.
export const PARTITIONED_STATISTICAL_THRESHOLD_WGSL = /* wgsl */ `
fn statisticalDistanceKey(distance: f32) -> u32 {
  let word = bitcast<u32>(distance);
  return select(word, 0u, word == 0x80000000u);
}

fn isPartitionedThresholdComplete() -> bool {
  let thresholdKey = statisticalDistanceKey(readThreshold(0u));
  return readMergedComplete(0u) == 1u &&
    (thresholdKey <= 0x7f7fffffu || thresholdKey == 0xbf800000u);
}
`;
