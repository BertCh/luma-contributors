// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/**
 * Largest neighbour list per splat. Matches the point-cloud neighbourhood capacity, whose output
 * this port accepts unchanged; a consumer walks one list inside one invocation.
 */
export const GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64;

/**
 * Fixed-stride neighbour lists of splat centres. The layout is the output layout of
 * `GPUPointCloudNeighborhoods` (`@luma-contributors/analysis/pointcloud-analysis`) run on
 * `scene.positions` with one query per scene row in scene order. Pass the producer's output views
 * (including `status` when supplied) and the same `capacity`. Omit the producer's `queryRows`
 * or ensure it is the identity sequence. For other query orders, reorder the lists, counts,
 * distances and status into scene order before passing them. The output views alone carry no
 * query map, and construction cannot verify the contents of a GPU view. An explicit query map
 * on this port is rejected.
 *
 * A neighbour search on a compact scene from `GPUSplatSimplify` or `GPUSplatVoxelMerge` relies
 * on NaN positions after the live prefix on every replay. `GPUPointCloudNeighborhoods` skips
 * nonfinite source positions before ranking neighbours. It has no scene mask input, so a stale
 * finite centre can take a slot even if the compact scene marks that row as masked.
 */
export type GPUSplatNeighborsPort = {
  /**
   * `rowCount * capacity` scene rows, query-major: row `i` lists its neighbours at
   * `indices[i * capacity .. i * capacity + min(counts[i], capacity))`, nearest first; unused
   * slots hold `0xffffffff`. A row never lists itself.
   */
  indices: GraphDataView<'uint32'>;
  /** Neighbours found per row; it can exceed `capacity`, in which case the nearest are listed. */
  counts: GraphDataView<'uint32'>;
  /** Optional squared centre distances, same layout as `indices`. */
  squaredDistances?: GraphDataView<'float32'>;
  /**
   * Optional packed uint32 producer status in scene row order. Bits are 1 for an invalid or
   * outside-grid query, 2 for truncation, and 4 when the search extends beyond certified support.
   */
  status?: GraphDataView<'uint32'>;
  /** List slots per row, in `[1, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY]`. Compile-time. */
  capacity: number;
};

/**
 * Checks formats, packing and lengths of a neighbour port at a consumer's construction.
 *
 * @param id Contributor ID, for the message.
 * @param neighbors Port to check.
 * @param rowCount Scene rows the lists belong to.
 * @param requirements Whether the consumer reads `squaredDistances`.
 */
export function validateSplatNeighborsPort(
  id: string,
  neighbors: GPUSplatNeighborsPort,
  rowCount: number,
  requirements: {squaredDistances?: boolean} = {}
): void {
  validateRequirement(id, neighbors !== undefined && neighbors !== null, 'neighbors must be given');
  validateRequirement(
    id,
    !('queryRows' in neighbors) || neighbors.queryRows === undefined,
    'neighbors.queryRows is unsupported; supply one query per scene row in scene order'
  );
  validateCapacity(
    id,
    'neighbors.capacity',
    neighbors.capacity,
    1,
    GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'
  );
  validateRequirement(
    id,
    neighbors.indices !== undefined && neighbors.counts !== undefined,
    'neighbors.indices and neighbors.counts must be given'
  );
  validateSinglePackedView(neighbors.indices, ['uint32'], `${id} neighbors.indices`);
  validateViewLength(id, 'neighbors.indices', neighbors.indices, rowCount * neighbors.capacity);
  validateSinglePackedView(neighbors.counts, ['uint32'], `${id} neighbors.counts`);
  validateViewLength(id, 'neighbors.counts', neighbors.counts, rowCount);
  if (requirements.squaredDistances) {
    validateRequirement(
      id,
      neighbors.squaredDistances !== undefined,
      'neighbors.squaredDistances must be given'
    );
  }
  if (neighbors.squaredDistances !== undefined) {
    validateSinglePackedView(
      neighbors.squaredDistances,
      ['float32'],
      `${id} neighbors.squaredDistances`
    );
    validateViewLength(
      id,
      'neighbors.squaredDistances',
      neighbors.squaredDistances,
      rowCount * neighbors.capacity
    );
  }
  if (neighbors.status !== undefined) {
    validateSinglePackedView(neighbors.status, ['uint32'], `${id} neighbors.status`);
    validateViewLength(id, 'neighbors.status', neighbors.status, rowCount);
  }
}
