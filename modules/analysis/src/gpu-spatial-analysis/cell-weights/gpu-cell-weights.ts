// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  describeGPUSpatialWeights,
  type GPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {
  CELL_WEIGHTS_COMMAND_NODE_COUNT,
  CELL_WEIGHTS_STORAGE_BINDING_COUNT,
  resolveCellWeightsParameters,
  type GPUCellWeightsDuplicatePolicy,
  type GPUCellWeightsNormalization
} from './cell-weights-parameters';
import {createCellWeightsNodes} from './cell-weights-kernels';

/** One uint32 row per field. Each field is written on every submission. */
export type GPUCellWeightsStatus = {
  /** Number of retained directed slots, equal to the final offset. */
  count: GraphDataView<'uint32'>;
  /** Exact directed slot count under the selected policies, before capacity clamping. */
  requiredCount: GraphDataView<'uint32'>;
  /** One when the edge slots were too small for requiredCount. */
  overflow: GraphDataView<'uint32'>;
  /** Original rows with invalid H3 IDs or rejected by duplicatePolicy. */
  invalidCount: GraphDataView<'uint32'>;
  /** One when all original rows were accepted and all their directed slots fit. */
  complete: GraphDataView<'uint32'>;
};

/** Caller-owned, packed CSR. All views, including status, use distinct buffers. */
export type GPUCellWeightsOutput = {
  /** One offset per original cell row, plus the terminal offset. */
  offsets: GraphDataView<'uint32'>;
  /** Original destination row numbers, ascending within each row. At least one allocated slot. */
  neighbors: GraphDataView<'uint32'>;
  /** Binary or row-standardized spatial weights. Same capacity as neighbors. */
  weights: GraphDataView<'float32'>;
  /** Unit cost per network edge, including optional self edges. Same capacity as neighbors. */
  costs: GraphDataView<'float32'>;
  status: GPUCellWeightsStatus;
};

/** Compile-time: options and view layouts. Per-frame: contents of cells. */
export type GPUCellWeightsProps = {
  /** Defaults to 'cell-weights'. */
  id?: string;
  /** Packed original H3 IDs as uint32 low/high words. Each input row remains a CSR row. */
  cells: GraphDataView<'uint32x2'>;
  /** Inclusive H3 disk radius in [0, 8]. Defaults to 1 (shared-edge contiguity). */
  radius?: number;
  /** Include a single diagonal slot per accepted row. Defaults to false. */
  includeSelf?: boolean;
  /** 'binary' (default) or 'row', dividing by the number of retained slots in each nonempty row. */
  normalization?: GPUCellWeightsNormalization;
  /** 'exclude' (default) drops every occurrence; 'first' accepts the lowest original row only. */
  duplicatePolicy?: GPUCellWeightsDuplicatePolicy;
  output: GPUCellWeightsOutput;
};

const OPERATION = 'GPUCellWeights';
const MAXIMUM_EDGE_CAPACITY = getCoreBindingElementLimit(4);
const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'] as const;

/**
 * Induced H3 disk adjacency over supplied cell IDs. Disks traverse the full H3 grid before
 * intersection with the supplied rows. Distinct resolutions form disjoint sets. Invalid and
 * excluded duplicate rows are empty and cannot appear as neighbors. Isolates keep their row.
 *
 * Capacity truncation keeps a deterministic prefix in original row and neighbor order. Row
 * standardization uses the retained degree after truncation (including an enabled diagonal).
 * Edge tails at or after status.count are unspecified. Inputs carry no coordinate context.
 */
export class GPUCellWeights implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUCellWeightsProps>;
  readonly estimatedCommandNodeCount = CELL_WEIGHTS_COMMAND_NODE_COUNT;
  readonly outputWeights: GPUSpatialWeights;
  /**
   * Shares offsets and neighbors with outputWeights. GPUNetworkReachability forwards failed
   * completeness to its required output.status.inputIncomplete. Each edge costs one graph hop.
   */
  readonly networkTopology: GPUNetworkTopology & {status: GPUCellWeightsStatus};
  private readonly parameters: ReturnType<typeof resolveCellWeightsParameters>;

  constructor(props: GPUCellWeightsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'cells',
      'radius',
      'includeSelf',
      'normalization',
      'duplicatePolicy',
      'output'
    ]);
    const id = captured.id ?? 'cell-weights';
    this.id = id;
    const identity = {id, contributor: OPERATION};
    validateSinglePackedView(captured.cells, ['uint32x2'], identity, 'cells');
    const rowCount = captured.cells.length;
    this.parameters = resolveCellWeightsParameters(id, rowCount, captured);
    validateRequirement(id, Boolean(captured.output), 'output must contain caller-owned CSR views');
    const destination = captureConstructionFields(captured.output, [
      'offsets',
      'neighbors',
      'weights',
      'costs',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(destination.status),
      'output.status must contain the five scalar views'
    );
    const status = captureWritableStatusFields(id, destination.status, STATUS_FIELDS);
    const output = Object.freeze({...destination, status});
    this.props = Object.freeze({...captured, output});

    validateSinglePackedView(output.offsets, ['uint32'], identity, 'output.offsets');
    validateSinglePackedView(output.neighbors, ['uint32'], identity, 'output.neighbors');
    validateSinglePackedView(output.weights, ['float32'], identity, 'output.weights');
    validateSinglePackedView(output.costs, ['float32'], identity, 'output.costs');
    validateViewLength(id, 'output.offsets', output.offsets, rowCount + 1);
    const capacity = output.neighbors.length;
    validateCapacity(id, 'output.neighbors.length', capacity, 1, MAXIMUM_EDGE_CAPACITY);
    validateViewLength(id, 'output.weights', output.weights, capacity);
    validateViewLength(id, 'output.costs', output.costs, capacity);
    for (const field of STATUS_FIELDS) {
      const path = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, path);
      validateViewLength(id, path, status[field], 1);
    }
    const usedBuffers = new Map([[getGraphViewBufferIdentity(captured.cells), 'cells']]);
    for (const [path, view] of Object.entries(getCellWeightsViews(this.props))) {
      if (path === 'cells') continue;
      const buffer = getGraphViewBufferIdentity(view);
      const previous = usedBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${path} must use a buffer distinct from ${previous}`
      );
      usedBuffers.set(buffer, path);
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const {offsets, neighbors, weights, costs} = output;
    const {radius, diskStride, includeSelf, normalization} = this.parameters;
    const maximumDegree = Math.min(diskStride, rowCount) - (includeSelf ? 0 : 1);
    this.outputWeights = describeGPUSpatialWeights(
      {offsets, neighbors, weights},
      {
        information: {
          rowCount,
          transform: normalization,
          symmetric:
            normalization === 'binary' && capacity >= rowCount * maximumDegree ? true : 'unknown',
          hasSelfWeights: includeSelf,
          provenance: {source: OPERATION, criterion: 'h3-disk', order: radius}
        },
        status
      }
    );
    this.networkTopology = {offsets, neighbors, weights: costs, status};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const maximumBindings = graph.device.limits.maxStorageBuffersPerShaderStage;
    validateRequirement(
      this.id,
      maximumBindings >= CELL_WEIGHTS_STORAGE_BINDING_COUNT,
      `device maxStorageBuffersPerShaderStage must be at least ${CELL_WEIGHTS_STORAGE_BINDING_COUNT}, received ${maximumBindings}`
    );
    const views = getCellWeightsViews(this.props);
    validateGraphChunkBindingRanges(graph, this.id, views);
    // The disk is the largest of the graph-owned row-proportional buffers.
    const diskBytes = this.props.cells.length * this.parameters.diskStride * 8;
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'H3 disk scratch',
      diskBytes,
      'reduce cells.length or radius'
    );
    validateCapacity(
      this.id,
      'H3 disk scratch byteLength',
      diskBytes,
      1,
      graph.device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
    return createCellWeightsNodes(graph, this.id, OPERATION, this.props, this.parameters);
  }
}

function getCellWeightsViews({cells, output}: GPUCellWeightsProps) {
  return {
    cells,
    'output.offsets': output.offsets,
    'output.neighbors': output.neighbors,
    'output.weights': output.weights,
    'output.costs': output.costs,
    'output.status.count': output.status.count,
    'output.status.requiredCount': output.status.requiredCount,
    'output.status.overflow': output.status.overflow,
    'output.status.invalidCount': output.status.invalidCount,
    'output.status.complete': output.status.complete
  };
}
