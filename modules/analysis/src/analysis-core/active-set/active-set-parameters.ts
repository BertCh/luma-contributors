// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Caps each full-size frontier or compaction scratch binding at 4 MiB. */
export const MAXIMUM_ACTIVE_SET_ROW_COUNT = 1_048_576;

/** Caps graph unrolling and keeps the whole-grid work counter within uint32. */
export const MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS = 1024;

export const ACTIVE_SET_WORKGROUP_SIZE = 64;
export const UNREACHED_ACTIVE_SET_ITERATION = 0xffffffff;

/** At this cap a packed luma.gl 10.0 scan has at most three levels and two offset passes.
 * Allow eight nodes for compaction, including normalization and scatter.
 */
export const ACTIVE_SET_COMPACTION_NODE_ALLOWANCE = 8;
