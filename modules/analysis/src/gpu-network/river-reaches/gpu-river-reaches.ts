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
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUTerrainStreamNetworkProps} from '../../gpu-terrain/hydrology/gpu-terrain-stream-network';
import {
  getNetworkPhysicalBuffer,
  getSubView,
  validateNetworkViewBindings
} from '../network-view-utils';
import {getRiverReachesCommandNodes} from './river-reaches-kernels';
import {
  GPU_RIVER_REACHES_MAXIMUM_CELL_COUNT,
  GPU_RIVER_REACHES_MAXIMUM_NODE_CAPACITY,
  GPU_RIVER_REACHES_MAXIMUM_REACH_CAPACITY,
  RIVER_REACH_ATTRIBUTE_INDEXES,
  RIVER_REACH_ATTRIBUTE_NAMES,
  RIVER_REACH_NODE_STATUS_FIELDS,
  RIVER_REACH_STATUS_FIELDS,
  RIVER_REACHES_COMMAND_NODE_ALLOWANCE,
  RIVER_REACHES_OPERATION
} from './river-reaches-parameters';

export type GPURiverReachesInput = Pick<
  GPUTerrainStreamNetworkProps['output'],
  'sourceCells' | 'targetCells' | 'lengths' | 'reachCount' | 'unresolvedCount'
> & {
  status: GPUTerrainStreamNetworkProps['output']['status'] & {
    /** When supplied, exactly 1 certifies upstream completeness for this submission. */
    complete?: GPUStatusScalar;
  };
};

export type GPURiverReachAttribute<Format extends 'uint32' | 'float32'> = {
  /** Reach-capacity rows for 'reach', or cellCount raster rows for either cell index. */
  values: GraphDataView<Format>;
  indexBy: (typeof RIVER_REACH_ATTRIBUTE_INDEXES)[number];
};

export type GPURiverReachesAttributes = {
  streamOrder?: GPURiverReachAttribute<'uint32'>;
  slope?: GPURiverReachAttribute<'float32'>;
  contributingArea?: GPURiverReachAttribute<'float32'>;
};

export type GPURiverReachesNodeStatus = {
  /** Live prefix of nodes.cellIds. Remaining CSR rows are empty. */
  count: GPUStatusScalar;
  /** Distinct endpoints of the valid live input reaches, before node truncation. */
  requiredCount: GPUStatusScalar;
  /** One if the node capacity dropped endpoints. */
  overflow: GPUStatusScalar;
};

export type GPURiverReachesStatus = {
  /** Live CSR edge prefix, equal to the terminal offset. */
  count: GPUStatusScalar;
  /** Valid reaches with both nodes retained, before edge clipping. A lower bound after earlier loss. */
  requiredCount: GPUStatusScalar;
  /** One if the edge capacity clipped reaches with both nodes retained. */
  overflow: GPUStatusScalar;
  /** One after node truncation, upstream overflow, or an input count beyond its row capacity. */
  candidateOverflow: GPUStatusScalar;
  /** Unresolved stream cell count forwarded from the terrain producer. */
  unresolvedCount: GPUStatusScalar;
  /** Live input reaches with an invalid endpoint or a negative/nonfinite length. */
  invalidCount: GPUStatusScalar;
  /** One if the complete extracted reach graph is present, with no reported loss. */
  complete: GPUStatusScalar;
};

export type GPURiverReachesOutput = {
  /** Directed CSR. Lengths are copied into weights in the terrain producer's units. */
  topology: Pick<GPUNetworkTopology, 'offsets' | 'neighbors' | 'weights'>;
  nodes: {
    /** Ascending original raster cell IDs. Its length is the node capacity. */
    cellIds: GraphDataView<'uint32'>;
    status: GPURiverReachesNodeStatus;
  };
  /** Original zero-based row in the compact terrain reach table, per CSR slot. */
  reachIds: GraphDataView<'uint32'>;
  /** Edge-aligned copies, required exactly for the corresponding supplied inputs. */
  attributes?: {
    streamOrder?: GraphDataView<'uint32'>;
    slope?: GraphDataView<'float32'>;
    contributingArea?: GraphDataView<'float32'>;
  };
  status: GPURiverReachesStatus;
};

export type GPURiverReachesProps = {
  id?: string;
  /** Number of cells in the terrain source grid, including cells outside the stream mask. */
  cellCount: number;
  /**
   * The terrain output or drainage recipe outputs.network. sourceCells sets the input reach
   * capacity. targetCells and lengths may have spare rows beyond that capacity.
   */
  reaches: GPURiverReachesInput;
  attributes?: GPURiverReachesAttributes;
  output: GPURiverReachesOutput;
};

/**
 * Builds a downstream network from the raster cell IDs at the endpoints of live directed reaches.
 * Intermediate polyline vertices do not create CSR rows. Within each CSR row, parallel reaches
 * retain their input order. Nodes are the distinct valid endpoints, keeping the lowest IDs if
 * node capacity is short. Reaches with a missing node are removed. Edge capacity then keeps a
 * prefix in CSR order. Retained nodes may be isolated after either truncation.
 *
 * Outputs use distinct caller-owned buffers, separate from all inputs. CSR offsets have exactly
 * node capacity + 1 rows. The terminal offset and every offset for a padding row equal the live
 * edge count. Read node IDs and edge columns through their respective count prefixes. Schedule
 * this contributor after extraction and before consumers. For GPUNetworkReachability, pass
 * output.status.complete as topology.status.complete and allocate a search inputIncomplete word.
 * Restrict start nodes to the live prefix.
 *
 * Compile-time: cellCount, capacities, port bindings, and attribute indexing choices. Per-frame:
 * all bound view contents. Scratch scales with input reach capacity and output node capacity.
 * No iteration or parameter buffer is used.
 */
export class GPURiverReaches implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = RIVER_REACHES_COMMAND_NODE_ALLOWANCE;
  private readonly props: Readonly<GPURiverReachesProps>;
  private readonly views: readonly GraphDataView[];

  constructor(inputProps: GPURiverReachesProps) {
    const settings = captureConstructionFields(inputProps, [
      'id',
      'cellCount',
      'reaches',
      'attributes',
      'output'
    ]);
    const id = settings.id ?? 'river-reaches';
    this.id = id;
    const identity = {id, contributor: RIVER_REACHES_OPERATION};
    const requireRecord = (value: unknown, path: string): void =>
      validateRequirement(
        identity,
        value != null && typeof value === 'object',
        `${path} must be an object`
      );
    requireRecord(settings.reaches, 'reaches');
    const reaches = captureConstructionFields(settings.reaches, [
      'sourceCells',
      'targetCells',
      'lengths',
      'reachCount',
      'unresolvedCount',
      'status'
    ]);
    requireRecord(reaches.status, 'reaches.status');
    requireRecord(settings.output, 'output');
    const output = captureConstructionFields(settings.output, [
      'topology',
      'nodes',
      'reachIds',
      'attributes',
      'status'
    ]);
    requireRecord(output.topology, 'output.topology');
    requireRecord(output.nodes, 'output.nodes');
    requireRecord(output.status, 'output.status');
    const nodes = captureConstructionFields(output.nodes, ['cellIds', 'status']);
    requireRecord(nodes.status, 'output.nodes.status');
    if (settings.attributes !== undefined) requireRecord(settings.attributes, 'attributes');
    if (output.attributes !== undefined) requireRecord(output.attributes, 'output.attributes');
    const attributeInputs =
      settings.attributes &&
      captureConstructionFields(settings.attributes, RIVER_REACH_ATTRIBUTE_NAMES);
    const captureAttribute = <Format extends 'uint32' | 'float32'>(
      attribute: GPURiverReachAttribute<Format> | undefined,
      path: string
    ) => {
      if (attribute === undefined) return undefined;
      requireRecord(attribute, path);
      return captureConstructionFields(attribute, ['values', 'indexBy']);
    };
    const props = Object.freeze({
      ...settings,
      reaches: Object.freeze({
        ...reaches,
        status: captureConstructionFields(reaches.status, ['overflow', 'complete'])
      }),
      attributes: Object.freeze({
        streamOrder: captureAttribute(attributeInputs?.streamOrder, 'attributes.streamOrder'),
        slope: captureAttribute(attributeInputs?.slope, 'attributes.slope'),
        contributingArea: captureAttribute(
          attributeInputs?.contributingArea,
          'attributes.contributingArea'
        )
      }),
      output: Object.freeze({
        ...output,
        topology: captureConstructionFields(output.topology, ['offsets', 'neighbors', 'weights']),
        nodes: Object.freeze({
          ...nodes,
          status: captureWritableStatusFields(
            identity,
            nodes.status,
            RIVER_REACH_NODE_STATUS_FIELDS,
            'output.nodes.status'
          )
        }),
        attributes:
          output.attributes &&
          captureConstructionFields(output.attributes, RIVER_REACH_ATTRIBUTE_NAMES),
        status: captureWritableStatusFields(identity, output.status, RIVER_REACH_STATUS_FIELDS)
      })
    });
    const {cellCount} = props;
    validateCapacity(identity, 'cellCount', cellCount, 1, GPU_RIVER_REACHES_MAXIMUM_CELL_COUNT);
    const inputViews = new Map<string, GraphDataView>();
    const outputViews = new Map<string, GraphDataView>();
    const checkView = (
      path: string,
      view: GraphDataView,
      format: 'uint32' | 'float32',
      length?: number
    ) => {
      validateSinglePackedView(view, [format], identity, path);
      if (length !== undefined) validateViewLength(identity, path, view, length);
      if (path.startsWith('output.')) outputViews.set(path, view);
      else inputViews.set(path, view);
    };
    const input = props.reaches;
    const result = props.output;
    checkView('reaches.sourceCells', input.sourceCells, 'uint32');
    const reachCapacity = input.sourceCells.length;
    validateCapacity(
      identity,
      'reaches.sourceCells.length',
      reachCapacity,
      0,
      GPU_RIVER_REACHES_MAXIMUM_REACH_CAPACITY
    );
    checkView('reaches.targetCells', input.targetCells, 'uint32');
    checkView('reaches.lengths', input.lengths, 'float32');
    for (const name of ['targetCells', 'lengths'] as const) {
      validateRequirement(
        identity,
        input[name].length >= reachCapacity,
        `reaches.${name} must have at least ${reachCapacity} rows`
      );
    }
    checkView('reaches.reachCount', input.reachCount, 'uint32', 1);
    checkView('reaches.unresolvedCount', input.unresolvedCount, 'uint32', 1);
    checkView('reaches.status.overflow', input.status.overflow, 'uint32', 1);
    if (input.status.complete !== undefined) {
      checkView('reaches.status.complete', input.status.complete, 'uint32', 1);
    }

    checkView('output.nodes.cellIds', result.nodes.cellIds, 'uint32');
    const nodeCapacity = result.nodes.cellIds.length;
    validateCapacity(
      identity,
      'output.nodes.cellIds.length',
      nodeCapacity,
      0,
      GPU_RIVER_REACHES_MAXIMUM_NODE_CAPACITY
    );
    checkView('output.topology.offsets', result.topology.offsets, 'uint32', nodeCapacity + 1);
    checkView('output.topology.neighbors', result.topology.neighbors, 'uint32');
    const edgeCapacity = result.topology.neighbors.length;
    validateCapacity(
      identity,
      'output.topology.neighbors.length',
      edgeCapacity,
      0,
      GPU_RIVER_REACHES_MAXIMUM_REACH_CAPACITY
    );
    checkView('output.topology.weights', result.topology.weights, 'float32', edgeCapacity);
    checkView('output.reachIds', result.reachIds, 'uint32', edgeCapacity);
    for (const name of RIVER_REACH_NODE_STATUS_FIELDS) {
      checkView(`output.nodes.status.${name}`, result.nodes.status[name], 'uint32', 1);
    }
    for (const name of RIVER_REACH_STATUS_FIELDS) {
      checkView(`output.status.${name}`, result.status[name], 'uint32', 1);
    }
    for (const name of RIVER_REACH_ATTRIBUTE_NAMES) {
      const attribute = props.attributes[name];
      const destination = result.attributes?.[name];
      const path = `attributes.${name}`;
      validateRequirement(
        identity,
        Boolean(attribute) === Boolean(destination),
        `output.${path} must be supplied exactly when ${path} is supplied`
      );
      if (!attribute || !destination) continue;
      validateOption(identity, `${path}.indexBy`, attribute.indexBy, RIVER_REACH_ATTRIBUTE_INDEXES);
      const format = name === 'streamOrder' ? 'uint32' : 'float32';
      checkView(
        `${path}.values`,
        attribute.values,
        format,
        attribute.indexBy === 'reach' ? reachCapacity : cellCount
      );
      checkView(`output.${path}`, destination, format, edgeCapacity);
    }

    const buffers = new Set([...inputViews.values()].map(getNetworkPhysicalBuffer));
    const owner = input.sourceCells.buffer.graph;
    for (const [path, view] of outputViews) {
      const buffer = getNetworkPhysicalBuffer(view);
      validateRequirement(identity, !buffers.has(buffer), `${path} must use a separate buffer`);
      buffers.add(buffer);
    }
    validateRequirement(
      identity,
      [...inputViews.values(), ...outputViews.values()].every(view => view.buffer.graph === owner),
      'reaches, attributes and output views must belong to one graph'
    );
    // Companion views are preflighted through their actual shader-binding prefixes.
    inputViews.delete('reaches.targetCells');
    inputViews.delete('reaches.lengths');
    this.views = [...inputViews.values(), ...outputViews.values()];
    this.props = props;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {reaches, output} = this.props;
    const reachCapacity = reaches.sourceCells.length;
    const nodeCapacity = output.nodes.cellIds.length;
    validateRequirement(
      this.id,
      reaches.sourceCells.buffer.graph === graph,
      'views must belong to the target graph'
    );
    const scratchByteLengths: [string, number][] = [
      [
        'endpoint scratch (2 × reaches.sourceCells.length)',
        2 * Uint32Array.BYTES_PER_ELEMENT * reachCapacity
      ]
    ];
    if (reachCapacity > 0 && nodeCapacity > 0 && output.topology.neighbors.length > 0) {
      scratchByteLengths.push([
        'CSR offset scratch (output.nodes.cellIds.length + 2)',
        (nodeCapacity + 2) * Uint32Array.BYTES_PER_ELEMENT
      ]);
    }
    for (const [name, byteLength] of scratchByteLengths) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        Math.max(Uint32Array.BYTES_PER_ELEMENT, byteLength),
        'reduce batch size or output capacity'
      );
    }
    for (const [name, byteLength] of scratchByteLengths) {
      validateMaximumCount(
        this.id,
        `${name} byte length`,
        byteLength,
        graph.device.limits.maxBufferSize,
        'device.limits.maxBufferSize'
      );
    }
    const prefix = <Format extends 'uint32' | 'float32'>(view: GraphDataView<Format>) =>
      view.length === reachCapacity ? view : getSubView(graph, view, 0, reachCapacity);
    const targetCells = prefix(reaches.targetCells);
    const lengths = prefix(reaches.lengths);
    // Zero-length columns have no shader bindings and may end at the end of an allocation.
    validateNetworkViewBindings(
      this.id,
      graph,
      [...this.views, targetCells, lengths].filter(view => view.length > 0)
    );
    return getRiverReachesCommandNodes(graph, this.id, {
      ...this.props,
      reaches: {...reaches, targetCells, lengths}
    });
  }
}
