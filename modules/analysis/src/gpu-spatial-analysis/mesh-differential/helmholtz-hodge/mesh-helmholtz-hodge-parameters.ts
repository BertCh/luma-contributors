// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MESH_HODGE_ID = 'mesh-helmholtz-hodge';
export const MESH_HODGE_OPERATION = 'GPUMeshHelmholtzHodge';
export const MESH_HODGE_STATUS_FIELDS = [
  'code',
  'complete',
  'converged',
  'iterationLimitReached'
] as const;

export const MESH_HODGE_DEFAULT_ITERATIONS = 64;
export const MESH_HODGE_DEFAULT_TOLERANCE_SQUARED = 1e-12;
/** Keeps the vertex-scaled PCG threshold and its comparison away from float32 underflow. */
export const MESH_HODGE_MINIMUM_TOLERANCE_SQUARED = Math.fround(1e-20);
/** Largest finite float32, the representation used by the PCG tolerance and reduction. */
export const MESH_HODGE_MAXIMUM_TOLERANCE_SQUARED = Math.fround(3.4028234663852886e38);
/** The published PCG scalar emitter can spell a float as a signed abstract integer token. */
export const MESH_HODGE_MAXIMUM_PCG_TOLERANCE_SQUARED = 2 ** 62;
/** Dividing by sqrt(vertexCount) bounds the sum of squared free-row loads near 2^126. */
export const MESH_HODGE_RIGHT_HAND_SIDE_NORM_BOUND = 2 ** 63;

/** Covers sort/scan/CSR, 129 component-labeling commands plus their arm, and PCG setup. */
export const MESH_HODGE_FIXED_NODE_ALLOWANCE = 1024;
/** Covers each upstream gated PCG round, including reductions and multi-block SpMV. */
export const MESH_HODGE_NODES_PER_ITERATION = 96;

/** Whole-projection failure codes. A finite PCG budget exit has SUCCESS and its own status word. */
export const MESH_HODGE_CODE = Object.freeze({
  SUCCESS: 0,
  INCOMPLETE_MESH: 1,
  COMPONENT_LIMIT: 2,
  NONFINITE_RIGHT_HAND_SIDE: 3,
  SOLVER_BREAKDOWN: 4,
  NONFINITE_PROJECTION: 5,
  RESIDUAL_CHECK_FAILED: 6
} as const);
