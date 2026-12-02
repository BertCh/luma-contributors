// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Each point can contribute eight float32x4 candidate boxes to one storage binding. */
export const GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT = 131_072;
/** Obstacle rows share the candidate/index bindings with the label boxes. */
export const GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT = 131_072;
/** Each priority round adds a gated decision, commit, reduction and gate update. */
export const GPU_POINT_LABEL_PLACEMENT_MAXIMUM_ROUNDS = 256;
export const GPU_POINT_LABEL_PLACEMENT_DEFAULT_ROUNDS = 32;
/** The square grid stores one offset per cell and uses float32 cell-center coordinates. */
export const GPU_POINT_LABEL_PLACEMENT_MAXIMUM_GRID_SIZE = 256;
export const GPU_POINT_LABEL_PLACEMENT_DEFAULT_GRID_SIZE = 64;
/** Bounds each local cell walk, including cells holding many competing labels. */
export const GPU_POINT_LABEL_PLACEMENT_MAXIMUM_CELL_OCCUPANCY = 256;
export const GPU_POINT_LABEL_PLACEMENT_DEFAULT_CELL_OCCUPANCY = 128;

/** Published GPUReduction uses a 256-way hierarchy for each packed scalar input. */
export const REDUCTION_WORKGROUP_SIZE = 256;
/** At most three packed levels plus publication, or one clear node for an empty input. */
export const REDUCTION_NODE_ALLOWANCE = 4;
/** One packed upstream GPUGridIndex at the named grid and row caps, including its scan and scatter. */
export const GRID_INDEX_NODE_ALLOWANCE = 32;
