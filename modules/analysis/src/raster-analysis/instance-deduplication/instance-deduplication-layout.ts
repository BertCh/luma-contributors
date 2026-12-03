// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Hard NMS resolves at most 1,024 ranks and ORs at most 32 words per selected box. */
export const MAXIMUM_DEDUPLICATION_BOX_COUNT = 1024;
/** Soft NMS reranks and decays up to 256 boxes on each of at most 256 selections. */
export const MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT = 256;
/** Bounds the dense overlap table, the adjacency row width and the parent walk. */
export const MAXIMUM_DEDUPLICATION_INSTANCE_COUNT = 256;
/** Limits cross-tile work to at most 120 overlapping tile pairs. */
export const MAXIMUM_DEDUPLICATION_TILE_COUNT = 16;
/** At most one possible edge for each unordered instance pair. */
export const MAXIMUM_DEDUPLICATION_PAIR_CAPACITY = 32640;
/** Bounds replay's atlas binding to 16 MiB and keeps cell totals exactly representable in f32. */
export const MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT = 2 ** 22;
/** Bounds the number of compiled gated mask union rounds to 64. */
export const MAXIMUM_DEDUPLICATION_ITERATIONS = 64;
export const DEFAULT_DEDUPLICATION_ITERATIONS = 16;

/** Keeps ordinary float32 rectangle union arithmetic finite, even at the supported extrema. */
export const MAXIMUM_DEDUPLICATION_BOX_COORDINATE = 2 ** 60;
export const DEDUPLICATION_BACKGROUND = 0xffffffff;
export const DEDUPLICATION_NO_OBSERVATION = 0xfffffffe;
