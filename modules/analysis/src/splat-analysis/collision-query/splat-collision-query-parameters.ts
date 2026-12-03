// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPLAT_COLLISION_QUERY_ID = 'gpu-splat-collision-query';

/** Caps each shape table at 16 MiB of prepared geometry. */
export const GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS = 262_144;

/** Maximum size of each bounded subtree walk, independent of scene and pose counts. @internal */
export const SPLAT_COLLISION_INDEX_SUBTREE_LEAVES = 32;

/** Storage bindings needed by the public BVH refits and the indexed walk. @internal */
export const SPLAT_COLLISION_INDEX_STORAGE_BINDINGS = 8;

/** Caps simultaneous pose/subtree walks and their four-word scratch at 16 MiB. */
export const GPU_SPLAT_COLLISION_QUERY_MAXIMUM_INDEX_TASKS = 1_048_576;

/** Topology dimensions for the published complete-binary BVH. @internal */
export function getSplatCollisionIndexLayout(sceneCount: number) {
  const depth = Math.ceil(Math.log2(Math.max(sceneCount, 1)));
  const leafCapacity = 2 ** depth;
  return {
    depth,
    leafCapacity,
    subtreeCount: Math.max(1, leafCapacity / SPLAT_COLLISION_INDEX_SUBTREE_LEAVES)
  };
}

/** Float32 parameter words in [sigmaLevel, maximumCollisionCount] order. */
export const GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH = 2;

/** Dimensionless positive contact margin treated as contact near tangency. */
export const GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE = 1e-4;

/** Fixed golden-section minimization budget, with one new objective sample per round. */
export const GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS = 32;

/** Per-frame settings. */
export type GPUSplatCollisionQuerySettings = {
  /** Gaussian semi-axis multiplier, a positive normal float32, defaulting to 3. */
  sigmaLevel?: number;
  /** Inclusive per-query count cap, 0 through MAXIMUM_ROWS, defaulting to MAXIMUM_ROWS. */
  maximumCollisionCount?: number;
};

/** Packs the confidence-ellipsoid multiplier and collision count cap for a float32 GPUParameterBuffer. */
export function getGPUSplatCollisionQueryParameterValues(
  settings: GPUSplatCollisionQuerySettings = {},
  id = SPLAT_COLLISION_QUERY_ID
): Float32Array {
  const sigmaLevel = settings.sigmaLevel ?? 3;
  // Subnormal parameters can be flushed to zero by float32 shader arithmetic.
  validateFiniteNumber(id, 'sigmaLevel', sigmaLevel, 2 ** -126, (2 - 2 ** -23) * 2 ** 127);
  const maximumCollisionCount =
    settings.maximumCollisionCount ?? GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS;
  validateCapacity(
    id,
    'maximumCollisionCount',
    maximumCollisionCount,
    0,
    GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
    'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS'
  );
  return new Float32Array([sigmaLevel, maximumCollisionCount]);
}
