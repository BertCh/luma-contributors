// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_NEIGHBORHOOD_MAXIMUM_CAPACITY as GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  type GPUFixedStrideNeighbors,
  type GPUNeighborhoodResult
} from '../../analysis-core/contracts/neighborhoods';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export {GPU_NEIGHBORHOOD_MAXIMUM_CAPACITY as GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY} from '../../analysis-core/contracts/neighborhoods';

/**
 * Fixed-stride neighbour lists of splat centres. The layout is the output layout of
 * `GPUPointCloudNeighborhoods` (`@luma-contributors/analysis/pointcloud-analysis`) run on
 * `scene.positions` with one query per scene row in scene order. Pass `outputNeighbors`
 * directly when the producer's `queryRows` is omitted and the positions views have the same
 * graph buffer handle, byte offset, length and format. Explicit query maps are rejected,
 * since construction cannot verify the contents of a GPU view. For externally prepared
 * lists, supply the fixed-stride views and capacity in scene order, including status if available.
 *
 * A neighbour search on a compact scene from `GPUSplatSimplify` or `GPUSplatVoxelMerge` relies
 * on NaN positions after the live prefix on every replay. `GPUPointCloudNeighborhoods` skips
 * nonfinite source positions before ranking neighbours. It has no scene mask input, so a stale
 * finite centre can take a slot even if the compact scene marks that row as masked.
 */
export type GPUSplatNeighborsPort = GPUFixedStrideNeighbors &
  Partial<Pick<GPUNeighborhoodResult, 'positions' | 'radius' | 'queryOrder'>>;

/**
 * Checks formats, packing and lengths of a neighbour port at a consumer's construction.
 *
 * @param id Contributor ID, for the message.
 * @param neighbors Port to check.
 * @param rowCount Scene rows the lists belong to.
 * @param requirements Scene positions and whether the consumer reads `squaredDistances`.
 */
export function validateSplatNeighborsPort(
  id: string,
  neighbors: GPUSplatNeighborsPort,
  rowCount: number,
  requirements: {scenePositions?: GraphDataView<'float32x3'>; squaredDistances?: boolean} = {}
): void {
  validateRequirement(id, neighbors !== undefined && neighbors !== null, 'neighbors must be given');
  const {positions} = neighbors;
  const {scenePositions} = requirements;
  if (positions && scenePositions) {
    validateRequirement(
      id,
      positions.buffer === scenePositions.buffer &&
        positions.byteOffset === scenePositions.byteOffset &&
        positions.length === scenePositions.length &&
        positions.format === scenePositions.format,
      'neighbors.positions must match the graph buffer handle, byte offset, length and format of scene.positions'
    );
  }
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
