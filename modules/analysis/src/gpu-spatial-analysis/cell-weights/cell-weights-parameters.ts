// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCellTopologyStride,
  GPU_CELL_TOPOLOGY_MAXIMUM_RADIUS
} from '../cell-topology/gpu-cell-topology';

/** Weight of each retained edge, before any consumer-specific transform. */
export type GPUCellWeightsNormalization = 'binary' | 'row';

/** Duplicate rows stay in the CSR row space even when excluded from adjacency. */
export type GPUCellWeightsDuplicatePolicy = 'exclude' | 'first';

/** At most one 128 MiB packed low/high-word disk binding. Also bounds all CSR prefix sums. */
const MAXIMUM_DISK_SLOT_COUNT = getCoreBindingElementLimit(8);
/** Both index-sort passes use at most eight radix digits, including hierarchical scans. */
const SORT_COMMAND_NODE_ALLOWANCE = 128;
/** One disk dispatch plus upload, graph glue, one scalar reduction and one exclusive scan. */
const OTHER_COMMAND_NODE_ALLOWANCE = 32;

export const CELL_WEIGHTS_COMMAND_NODE_COUNT =
  2 * SORT_COMMAND_NODE_ALLOWANCE + OTHER_COMMAND_NODE_ALLOWANCE;
/** Offset publication binds three inputs and five destinations. */
export const CELL_WEIGHTS_STORAGE_BINDING_COUNT = 8;

/** Resolves only compile-time options. This contributor has no numeric runtime parameters. */
export function resolveCellWeightsParameters(
  id: string,
  rowCount: number,
  options: {
    radius?: number;
    includeSelf?: boolean;
    normalization?: GPUCellWeightsNormalization;
    duplicatePolicy?: GPUCellWeightsDuplicatePolicy;
  }
) {
  const {
    radius = 1,
    includeSelf = false,
    normalization = 'binary',
    duplicatePolicy = 'exclude'
  } = options;
  validateCapacity(id, 'radius', radius, 0, GPU_CELL_TOPOLOGY_MAXIMUM_RADIUS);
  validateRequirement(id, typeof includeSelf === 'boolean', 'includeSelf must be a boolean');
  validateOption(id, 'normalization', normalization, ['binary', 'row']);
  validateOption(id, 'duplicatePolicy', duplicatePolicy, ['exclude', 'first']);
  const diskStride = getCellTopologyStride('h3', {type: 'disk', k: radius});
  validateCapacity(
    id,
    'cells.length',
    rowCount,
    1,
    Math.floor(MAXIMUM_DISK_SLOT_COUNT / diskStride)
  );
  return {radius, includeSelf, normalization, duplicatePolicy, diskStride};
}
