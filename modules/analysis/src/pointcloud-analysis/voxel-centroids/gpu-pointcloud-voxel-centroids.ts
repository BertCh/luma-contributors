// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  type GPUSpatialContext,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validatePointCloudPackedViews} from '../operations/pointcloud-kernel-nodes';
import {
  GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS,
  GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
} from '../operations/pointcloud-limits';
import {getVoxelCentroidNodes, getVoxelCentroidTreeShape} from './voxel-centroids-nodes';
import {
  GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH,
  POINT_CLOUD_VOXEL_CENTROIDS_ID
} from './voxel-centroids-parameters';

/** Every integer population and tree weight through this count is exact in float32. */
export const GPU_POINT_CLOUD_VOXEL_CENTROIDS_MAXIMUM_POINT_COUNT = 2 ** 24;

// Allows for up to eight radix digits, including each digit's parallel scan stages.
const VOXEL_CENTROIDS_SORT_NODE_ALLOWANCE = 512;

export type GPUPointCloudVoxelCentroidsOutput = {
  /** Exact population per voxel. Zero is also the validity convention for dense voxels. */
  counts: GraphDataView<'uint32'>;
  /** Arithmetic means of member XYZ positions. Empty voxels hold [0, 0, 0]. */
  centroids: GraphDataView<'float32x3'>;
  /** Smallest source row ID in each voxel, or 0xffffffff for an empty voxel. */
  representatives: GraphDataView<'uint32'>;
  /** One uint32 word. 1 certifies the result for the supplied grid and eligibility rules. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUPointCloudVoxelCentroidsProps = {
  id?: string;
  /** Packed XYZ in one Cartesian local frame. */
  positions: GraphDataView<'float32x3'>;
  /** Optional source-row mask. Nonzero rows are eligible. */
  mask?: GraphDataView<'uint32'>;
  /** Packed origin and voxel size. The size must be at most 2^127 divided by the next power of two at or above the largest grid dimension. */
  parameters: GraphDataView<'float32'>;
  /** Positive X/Y/Z dimensions. Rows are laid out X fastest, then Y, then Z. */
  gridSize: readonly [number, number, number];
  /** Planar Cartesian in the same linear units along all three axes. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned dense outputs, each exactly the grid size, plus one completeness word. */
  output: GPUPointCloudVoxelCentroidsOutput;
};

const UINT32_PORT = {required: true, viewType: 'data', formats: ['uint32']} as const;
const POSITION_PORT = {required: true, viewType: 'data', formats: ['float32x3']} as const;

/**
 * Produces dense per-part statistics for GPUPointCloudVoxelMerge. Valid finite, unmasked points
 * inside the half-open grid participate. The stable sort and a fixed tree of float32 means avoid
 * unordered additions and sums that overflow even though their mean is finite. Invalid runtime
 * grid parameters publish empty voxels and complete = 0, including on a zero-point submission.
 *
 * Per-frame: positions, mask and parameter contents. Compile-time: gridSize, spatialContext,
 * ID, presence of mask, and view shapes. No GPU buffers are owned by the contributor.
 */
export class GPUPointCloudVoxelCentroids implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  readonly props: Readonly<
    Omit<GPUPointCloudVoxelCentroidsProps, 'output'> & {
      output: Readonly<Omit<GPUPointCloudVoxelCentroidsOutput, 'status'>> & {
        readonly status: Readonly<GPUPointCloudVoxelCentroidsOutput['status']>;
      };
    }
  >;
  private readonly voxelCount: number;

  constructor(inputProps: GPUPointCloudVoxelCentroidsProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'mask',
      'parameters',
      'gridSize',
      'spatialContext',
      'output'
    ]);
    this.id = props.id ?? POINT_CLOUD_VOXEL_CENTROIDS_ID;
    validateRequirement(
      this.id,
      Array.isArray(props.gridSize) && props.gridSize.length === 3,
      'gridSize must have exactly three dimensions'
    );
    const gridSize = Object.freeze([
      props.gridSize[0],
      props.gridSize[1],
      props.gridSize[2]
    ] as const);
    gridSize.forEach((dimension, axis) =>
      validateCapacity(
        this.id,
        `gridSize[${axis}]`,
        dimension,
        1,
        GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS
      )
    );
    this.voxelCount = gridSize[0] * gridSize[1] * gridSize[2];
    validateMaximumCount(
      this.id,
      'gridSize voxel count',
      this.voxelCount,
      GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
    );
    this.spatialContext = resolveGPUSpatialContext(this.id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });

    validateRequirement(this.id, Boolean(props.output), 'output must be given');
    const output = captureConstructionFields(props.output, [
      'counts',
      'centroids',
      'representatives',
      'status'
    ]);
    validateRequirement(this.id, Boolean(output.status), 'output.status must be given');
    const status = captureWritableStatusFields(this.id, output.status, ['complete']);
    const inputs = {positions: props.positions, mask: props.mask, parameters: props.parameters};
    const outputs = {
      'output.counts': output.counts,
      'output.centroids': output.centroids,
      'output.representatives': output.representatives,
      'output.status.complete': status.complete
    };
    validatePointCloudPackedViews(this.id, inputs, outputs, undefined, {
      positions: POSITION_PORT,
      mask: {...UINT32_PORT, required: false},
      parameters: {required: true, viewType: 'data', formats: ['float32']},
      'output.counts': UINT32_PORT,
      'output.centroids': POSITION_PORT,
      'output.representatives': UINT32_PORT,
      'output.status.complete': UINT32_PORT
    });
    validateCapacity(
      this.id,
      'positions.length',
      props.positions.length,
      0,
      GPU_POINT_CLOUD_VOXEL_CENTROIDS_MAXIMUM_POINT_COUNT
    );
    if (props.mask) validateViewLength(this.id, 'mask', props.mask, props.positions.length);
    validateViewLength(
      this.id,
      'parameters',
      props.parameters,
      GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH
    );
    validateViewLength(this.id, 'output.counts', output.counts, this.voxelCount);
    validateViewLength(this.id, 'output.centroids', output.centroids, this.voxelCount);
    validateViewLength(this.id, 'output.representatives', output.representatives, this.voxelCount);
    validateViewLength(this.id, 'output.status.complete', status.complete, 1);

    this.props = Object.freeze({
      ...props,
      gridSize,
      spatialContext: this.spatialContext,
      output: Object.freeze({...output, status})
    });
    this.estimatedCommandNodeCount = props.positions.length
      ? 4 +
        VOXEL_CENTROIDS_SORT_NODE_ALLOWANCE +
        getVoxelCentroidTreeShape(props.positions.length).levelCount
      : 2;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getVoxelCentroidNodes(graph, this.id, this.props, this.voxelCount);
  }
}
