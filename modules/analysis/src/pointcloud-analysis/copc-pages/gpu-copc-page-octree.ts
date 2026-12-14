// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUPointCloudOctree,
  GPU_POINT_CLOUD_OCTREE_NODE_STRIDE
} from '@luma.gl/graph/gpu-pointcloud';
import {captureWritableStatusFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {COPC_MAXIMUM_BATCH_SIZE} from './copc-page-limits';
import {
  COPC_OCTREE_STATUS_FIELDS,
  createCOPCOctreeStatusNode,
  type GPUCOPCPageOctreeStatus
} from './copc-page-octree-status';
import type {COPCPointCloudPage} from './copc-point-cloud-pages';

const COPC_PAGE_OCTREE_ID = 'gpu-copc-page-octree';
// Published octree limits: ten 3-bit Morton digits and at most ten subcell sampling levels.
const MAXIMUM_OCTREE_DEPTH = 10;
const MAXIMUM_SAMPLING_LEVELS = 10;
const PACKED_STATUS_LENGTH = 4;
// At the point cap, the 10.0.0 radix sort uses eight digits and at most five nodes per scan.
const SORT_COMMAND_NODE_ALLOWANCE = 56;
// At most 11 direct dispatches and four scans of at most five commands each per level.
const COMMAND_NODE_ALLOWANCE_PER_LEVEL = 31;
// Three resets, Morton keys, initialization and named-status publication.
const FIXED_COMMAND_NODE_COUNT = 6;
const MINIMUM_FLOAT32_NORMAL = 2 ** -126;
const FLOAT32_RELATIVE_SPACING = 2 ** -23;

export type GPUCOPCPageOctreeOutput = {
  /** Batch-local point row indices. Index page.cloud.data.sourceRows for the original node ordinals. */
  pointIndices: GraphDataView<'uint32'>;
  /** Breadth-first records with the upstream eight-word layout. Length is eight times node capacity. */
  nodes: GraphDataView<'uint32'>;
  /** Counts describe octree nodes, invalidCount describes point rows, and approximation describes source decoding. */
  status: GPUCOPCPageOctreeStatus;
};

export type GPUCOPCPageOctreeProps = {
  id?: string;
  page: COPCPointCloudPage;
  /** An immutable packed view populated by page.cloud.addToGraph. */
  positions: GraphDataView<'float32x3'>;
  /** Defaults to six subdivisions below the root. */
  maximumDepth?: number;
  /** Maximum points sampled at each nonterminal node. Defaults to 64. */
  nodePointLimit?: number;
  /** Log2 of the sampling cell count per axis. Defaults to two. */
  samplingLevels?: number;
  output: GPUCOPCPageOctreeOutput;
};

/**
 * One immutable, additive luma.gl octree for one decoded COPC page. Node ranges collectively
 * own each accepted row once. A page's cube, construction settings, and all view shapes are
 * compile-time. The padded cube extent and its upper faces must remain finite in float32.
 * This can reject extreme coordinates even when an unpadded cube would fit. The contributor
 * has no per-frame parameters or owned device buffers.
 */
export class GPUCOPCPageOctree implements GPUCommandNodeProducer {
  readonly id: string;
  readonly nodeId: string;
  readonly nodeRowOffset: number;
  readonly estimatedCommandNodeCount: number;
  /** Minimum corner of the octree in the shared local coordinate frame. */
  readonly origin: readonly [number, number, number];
  /** Cube extent in the shared local coordinate units. */
  readonly size: number;
  private readonly octree: Omit<ConstructorParameters<typeof GPUPointCloudOctree>[0], 'status'>;
  private readonly status: GPUCOPCPageOctreeStatus;

  constructor(props: GPUCOPCPageOctreeProps) {
    const {
      page,
      positions,
      output,
      maximumDepth = 6,
      nodePointLimit = 64,
      samplingLevels = 2
    } = props;
    const id = props.id ?? `${COPC_PAGE_OCTREE_ID}-${page?.nodeId}-${page?.nodeRowOffset}`;
    validateRequirement(
      COPC_PAGE_OCTREE_ID,
      typeof id === 'string' && id.length > 0,
      'id must be a nonempty string'
    );
    this.id = id;
    validateRequirement(
      id,
      page?.cloud?.data?.positions instanceof Float32Array,
      'page must be a decoded COPC point-cloud page'
    );
    this.nodeId = page.nodeId;
    this.nodeRowOffset = page.nodeRowOffset;
    const {pointCount, data} = page.cloud;
    validateCapacity(id, 'page.cloud.pointCount', pointCount, 1, COPC_MAXIMUM_BATCH_SIZE);
    validateRequirement(
      id,
      data.positions.length === pointCount * 3,
      'page.cloud.data.positions must contain three coordinates per point'
    );
    validateCapacity(id, 'maximumDepth', maximumDepth, 0, MAXIMUM_OCTREE_DEPTH);
    validateCapacity(id, 'nodePointLimit', nodePointLimit, 1, COPC_MAXIMUM_BATCH_SIZE);
    validateCapacity(id, 'samplingLevels', samplingLevels, 1, MAXIMUM_SAMPLING_LEVELS);
    validateSinglePackedView(positions, ['float32x3'], `${id} positions`, id);
    validateViewLength(id, 'positions', positions, pointCount);

    const statusProps = output?.status;
    validateRequirement(
      id,
      statusProps != null && typeof statusProps === 'object',
      'output must provide nodes, pointIndices and named scalar status views'
    );
    const {nodes, pointIndices} = output;
    const status = captureWritableStatusFields(id, statusProps, COPC_OCTREE_STATUS_FIELDS);
    validateSinglePackedView(nodes, ['uint32'], `${id} output.nodes`, id);
    validateCapacity(
      id,
      'output.nodes capacity (eight uint32 words per node)',
      nodes.length / GPU_POINT_CLOUD_OCTREE_NODE_STRIDE,
      1,
      COPC_MAXIMUM_BATCH_SIZE
    );
    validateSinglePackedView(pointIndices, ['uint32'], `${id} output.pointIndices`, id);
    validateViewLength(id, 'output.pointIndices', pointIndices, pointCount);
    for (const name of COPC_OCTREE_STATUS_FIELDS) {
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    const outputs = {'output.nodes': nodes, 'output.pointIndices': pointIndices, ...status};
    // The upstream tree writes nodes and indices in separate dispatches. Only the named status
    // views are bound together as writable destinations by this wrapper.
    validateDisjointWritableViews(id, status, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, {positions});

    const cube = getPageCube(id, data.positions);
    this.origin = cube.origin;
    this.size = cube.size;
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_COUNT +
      SORT_COMMAND_NODE_ALLOWANCE +
      (maximumDepth + 1) * COMMAND_NODE_ALLOWANCE_PER_LEVEL;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.status = status;
    this.octree = Object.freeze({
      id: `${id}-internal-octree`,
      positions,
      pointIndices,
      nodes,
      maximumDepth,
      nodePointLimit,
      samplingLevels,
      origin: this.origin,
      size: this.size
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, octree, status} = this;
    const {positions, pointIndices, nodes} = octree;
    validateGraphChunkBindingRanges(graph, id, {positions, pointIndices, nodes, ...status});
    const scratchWords = Math.max(3 * positions.length, 16, PACKED_STATUS_LENGTH);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'octree page scratch',
      scratchWords * 4,
      'reduce batchSize'
    );
    const packedStatus = createTransientView(
      graph,
      `${id}-internal-status`,
      'uint32',
      PACKED_STATUS_LENGTH
    );
    return [
      ...new GPUPointCloudOctree({...octree, status: packedStatus}).getCommandNodes(graph),
      createCOPCOctreeStatusNode(
        graph,
        id,
        packedStatus,
        status,
        positions.length,
        nodes.length / GPU_POINT_CLOUD_OCTREE_NODE_STRIDE
      )
    ];
  }
}

function getPageCube(
  id: string,
  positions: Float32Array
): {origin: readonly [number, number, number]; size: number} {
  const minimum: [number, number, number] = [Infinity, Infinity, Infinity];
  const maximum: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let component = 0; component < positions.length; component++) {
    const axis = component % 3;
    minimum[axis] = Math.min(minimum[axis], positions[component]);
    maximum[axis] = Math.max(maximum[axis], positions[component]);
  }
  const extent = Math.max(...maximum.map((value, axis) => value - minimum[axis]));
  const magnitude = Math.max(...maximum.map(Math.abs), ...minimum.map(Math.abs));
  // Padding covers rounding of the extent and shader addition, and gives coincident points a cube.
  const size = Math.fround(
    extent + Math.max(MINIMUM_FLOAT32_NORMAL, magnitude * FLOAT32_RELATIVE_SPACING)
  );
  validateRequirement(
    id,
    Number.isFinite(size) &&
      size > 0 &&
      minimum.every((value, axis) => {
        const upper = Math.fround(value + size);
        return Number.isFinite(upper) && upper > value && upper >= maximum[axis];
      }),
    'page.cloud.positions must fit a finite positive float32 cube after padding in the shared origin; choose a closer origin or a smaller spatial extent'
  );
  return {origin: Object.freeze(minimum), size};
}
