// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Reserve the terrain producer's two sentinel cell IDs (0xfffffffe and 0xffffffff).
export const GPU_RIVER_REACHES_MAXIMUM_CELL_COUNT = 0xfffffffe;
// Each reach contributes two keys to GPUSort, whose maximum logical length is 2^31.
export const GPU_RIVER_REACHES_MAXIMUM_REACH_CAPACITY = 0x40000000;
// GPUCOOToCSR requires a row count below 0xffffffff, including the private padding row.
export const GPU_RIVER_REACHES_MAXIMUM_NODE_CAPACITY = 0xfffffffd;

// A 32-bit radix sort has eight digits at most, each with one histogram, one bounded
// hierarchical scan and one scatter. A single workgroup runs a small bitonic sort.
const SORT_COMMAND_NODE_ALLOWANCE = 96;
// One packed scan (up to seven nodes), two packed reductions (up to five each), one packed
// COO conversion (three), and up to sixteen reach-specific or empty-publication passes.
const OTHER_COMMAND_NODE_ALLOWANCE = 40;
export const RIVER_REACHES_COMMAND_NODE_ALLOWANCE =
  2 * SORT_COMMAND_NODE_ALLOWANCE + OTHER_COMMAND_NODE_ALLOWANCE;

export const RIVER_REACHES_OPERATION = 'GPURiverReaches';
export const RIVER_REACH_ATTRIBUTE_NAMES = ['streamOrder', 'slope', 'contributingArea'] as const;
export const RIVER_REACH_ATTRIBUTE_INDEXES = ['reach', 'source-cell', 'target-cell'] as const;
export const RIVER_REACH_NODE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
export const RIVER_REACH_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'unresolvedCount',
  'invalidCount',
  'complete'
] as const;
