// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const INTERVAL_OVERLAP_JOIN_ID = 'interval-overlap-join';
export const INTERVAL_OVERLAP_JOIN_OPERATION = 'GPUIntervalOverlapJoin';

// Two time words per row and one scan word per combined row fit in core WebGPU's 128 MiB
// storage binding at this per-side limit. Actual binding ranges are checked against the device.
export const INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT = 0x00ffffff;
// Reserve space in uint32 invocation indexing for padded dispatch lanes and binding offsets.
export const INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY = 0x3fffffff;
// The same workgroup size must drive both the indirect dispatch and its consumers.
export const INTERVAL_OVERLAP_JOIN_PAIR_WORKGROUP_SIZE = 256;

export const INTERVAL_OVERLAP_JOIN_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'maskedCount',
  'emptyCount',
  'invalidCount'
] as const;

export const INTERVAL_OVERLAP_ROW_CLASS = {
  usable: 0,
  masked: 1,
  empty: 2,
  reversed: 3
} as const;

// An upstream packed scan has at most four hierarchy levels and three offset passes at
// this row limit. Keep extra headroom as in GPUAsOfJoin. A 32-bit radix sort has eight digits.
const SCAN_COMMAND_NODE_ALLOWANCE = 11;
const SORT_COMMAND_NODE_ALLOWANCE = 8 * (2 + SCAN_COMMAND_NODE_ALLOWANCE);
// Three packed diagnostic reductions, each with at most four levels plus publication.
const DIAGNOSTIC_COMMAND_NODE_ALLOWANCE = 1 + 3 * 5;
// Four stable sort passes, two packed scans for the split-word sum, and local graph passes.
export const INTERVAL_OVERLAP_JOIN_COMMAND_NODE_ALLOWANCE =
  4 * SORT_COMMAND_NODE_ALLOWANCE +
  2 * SCAN_COMMAND_NODE_ALLOWANCE +
  DIAGNOSTIC_COMMAND_NODE_ALLOWANCE +
  16;
