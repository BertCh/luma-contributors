// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Eight class strengths per cell fit a 128 MiB binding at the SLIC cell limit. */
export const MAXIMUM_SUPERPIXEL_REFINEMENT_CLASS_COUNT = 8;
/** Each round adds three command nodes to the graph. */
export const MAXIMUM_SUPERPIXEL_REFINEMENT_ITERATIONS = 64;
export const DEFAULT_SUPERPIXEL_REFINEMENT_ITERATIONS = 32;

/** Values of the refinement's per-cell diagnostics raster. */
export const GPU_RASTER_SUPERPIXEL_CLASS_DIAGNOSTICS = {
  missing: 0,
  classified: 1,
  noSeedPath: 2,
  tied: 3,
  conflictingSeeds: 4,
  invalidSeed: 5
} as const;

/** One word each for usable source, complete source, rounds, stable, changed, invalid and unresolved. */
export const SUPERPIXEL_REFINEMENT_STATE_WORDS = 7;
export const SUPERPIXEL_REFINEMENT_INVALID_ROWS_WORD = 5;
export const SUPERPIXEL_REFINEMENT_UNRESOLVED_REGIONS_WORD = 6;
/** Two words per cell for the seed bounds and two per cell for the class and diagnostics. */
export const SUPERPIXEL_REFINEMENT_REGION_WORDS = 2;
/** Two GPU-written indirect dispatch triples. */
export const SUPERPIXEL_REFINEMENT_GATE_BYTES = 24;
/** Published GPUReduction uses 256-wide workgroups and at most three uint32 workgroup planes. */
export const SUPERPIXEL_REFINEMENT_REDUCTION_WORKGROUP_SIZE = 256;
export const SUPERPIXEL_REFINEMENT_REDUCTION_STORAGE_BYTES =
  3 * SUPERPIXEL_REFINEMENT_REDUCTION_WORKGROUP_SIZE * 4;
/** At most three 256-way reduction levels for 2^22 rows, plus the final scalar publication. */
const REFINEMENT_REDUCTION_NODE_ALLOWANCE = 4;

export function getSuperpixelRefinementNodeCount(maximumIterations: number): number {
  return 7 + 3 * maximumIterations + 2 * REFINEMENT_REDUCTION_NODE_ALLOWANCE;
}
