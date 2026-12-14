// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {validateGPUNetworkTopology} from '../../../analysis-core/contracts/network-topology';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkOptimizationBindings} from '../network-optimization-bindings';
import {
  getDeltaSteppingRoutingNodes,
  getDeltaSteppingRoutingScratchLengths
} from './delta-stepping-routing-nodes';
import {
  DEFAULT_DELTA_STEPPING_ITERATIONS,
  DELTA_STEPPING_ROUTING_ID,
  DELTA_STEPPING_STATUS_FIELDS,
  MAXIMUM_DELTA_STEPPING_BUCKET_COUNT,
  MAXIMUM_DELTA_STEPPING_EDGE_COUNT,
  MAXIMUM_DELTA_STEPPING_EDGE_ROWS,
  MAXIMUM_DELTA_STEPPING_ITERATIONS,
  MAXIMUM_DELTA_STEPPING_SOURCE_COUNT,
  MAXIMUM_DELTA_STEPPING_VERTEX_ROWS,
  type GPUNetworkDeltaSteppingRoutingProps
} from './delta-stepping-routing-parameters';

/**
 * Bounded one-to-all delta-stepping on caller-owned directed CSR, independently per source row.
 *
 * A logical bucket holds the pending labels with exact floor(distance / delta) from the stored
 * binary32 values. Drain light edges (weight <= delta), revisiting decreased labels within the
 * bucket, then relax heavy edges from the drained vertices using their latest labels. Select
 * the next nonempty bucket on the GPU. When the minimum pending label exceeds the bucket range
 * after the heavy phase, that source stops with candidateOverflow. Each addition rounds to
 * binary32, ties to even. An edge extension from a drained label that rounds to infinity
 * reports invalid routing for that source and leaves the finite labels available.
 *
 * Order predecessors by fewest edges among tight paths, then by parent node, then by original
 * CSR slot. Each predecessor decreases the hop count by one, even for zero-cost cycles. Partial
 * runs publish tentative distances and the tight, source-rooted paths found so far.
 *
 * Compile-time: the packed view shapes and identities, bucketCount and maximumIterations.
 * Per-frame: CSR, sources and the parameter view contents. Missing CSR slots (out-of-range
 * neighbors), unused tail slots and closed edges (nonfinite or negative weights) are skipped.
 * Invalid offsets and invalid delta invalidate all sources. Out-of-range sources fail independently.
 * Empty batches and graphs with no traversable edges require zero routing work.
 *
 * Work per distance phase or path wave is O(sources * (nodes + edge slots)); scratch is
 * O(edge slots + sources * nodes), independent of bucketCount. Storage bindings and the
 * compile-time iteration budget limit the supported workloads.
 */
export class GPUNetworkDeltaSteppingRouting implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUNetworkDeltaSteppingRoutingProps;
  private readonly nodeCount: number;
  private readonly edgeCount: number;
  private readonly maximumIterations: number;

  constructor(props: GPUNetworkDeltaSteppingRoutingProps) {
    const {
      id = DELTA_STEPPING_ROUTING_ID,
      topology,
      sources,
      parameters,
      output,
      bucketCount,
      maximumIterations = DEFAULT_DELTA_STEPPING_ITERATIONS
    } = captureConstructionFields(props, [
      'id',
      'topology',
      'sources',
      'parameters',
      'output',
      'bucketCount',
      'maximumIterations'
    ]);
    validateRequirement(id, topology != null, 'topology must supply packed CSR views');
    validateRequirement(
      id,
      topology.status === undefined,
      'topology.status requires a status-aware handoff'
    );
    const topologyViews = captureConstructionFields(topology, ['offsets', 'neighbors', 'weights']);
    const {nodeCount, edgeCount} = validateGPUNetworkTopology(id, topologyViews, {weights: true});
    validateCapacity(id, 'bucketCount', bucketCount, 1, MAXIMUM_DELTA_STEPPING_BUCKET_COUNT);
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      MAXIMUM_DELTA_STEPPING_ITERATIONS
    );
    validateMaximumCount(
      id,
      'topology.offsets node count',
      nodeCount,
      MAXIMUM_DELTA_STEPPING_VERTEX_ROWS
    );
    validateMaximumCount(
      id,
      'topology.neighbors length',
      edgeCount,
      MAXIMUM_DELTA_STEPPING_EDGE_COUNT
    );
    validateSinglePackedView(sources, ['uint32'], `${id} sources`);
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, 1);
    validateRequirement(
      id,
      output != null,
      'output must supply costs, predecessorEdges, routingStatus and status'
    );
    const outputs = captureConstructionFields(output, [
      'costs',
      'predecessorEdges',
      'routingStatus',
      'status'
    ]);
    validateRequirement(
      id,
      outputs.status != null,
      'output.status must supply complete, iterationLimitReached and candidateOverflow'
    );
    const status = captureWritableStatusFields(id, outputs.status, DELTA_STEPPING_STATUS_FIELDS);
    const vertexRows = sources.length * nodeCount;
    validateMaximumCount(id, 'sources.length', sources.length, MAXIMUM_DELTA_STEPPING_SOURCE_COUNT);
    validateMaximumCount(
      id,
      'sources.length times node count',
      vertexRows,
      MAXIMUM_DELTA_STEPPING_VERTEX_ROWS
    );
    validateMaximumCount(
      id,
      'sources.length times edge count',
      sources.length * edgeCount,
      MAXIMUM_DELTA_STEPPING_EDGE_ROWS
    );
    validateSinglePackedView(outputs.costs, ['float32'], `${id} output.costs`);
    validateSinglePackedView(outputs.predecessorEdges, ['uint32'], `${id} output.predecessorEdges`);
    validateSinglePackedView(outputs.routingStatus, ['uint32'], `${id} output.routingStatus`);
    validateViewLength(id, 'output.costs', outputs.costs, vertexRows);
    validateViewLength(id, 'output.predecessorEdges', outputs.predecessorEdges, vertexRows);
    validateViewLength(id, 'output.routingStatus', outputs.routingStatus, sources.length);
    for (const field of ['complete', 'iterationLimitReached', 'candidateOverflow'] as const) {
      validateRequirement(
        id,
        status[field] != null,
        `output.status.${field} must supply one uint32 row`
      );
    }
    for (const [name, view] of Object.entries(status)) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }

    this.id = id;
    this.nodeCount = nodeCount;
    this.edgeCount = edgeCount;
    this.maximumIterations = maximumIterations;
    this.props = {
      topology: topologyViews,
      sources,
      parameters,
      bucketCount,
      output: {...outputs, status}
    };
    const inputs = this.getInputs();
    const destinations = this.getDestinations();
    validateGraphOutputsDisjointFromInputs(id, destinations, inputs);
    validateDisjointWritableViews(id, destinations, {separateDispatches: true});
    if (sources.length > 0) {
      validateDisjointWritableViews(
        id,
        {'output.costs': outputs.costs, 'output.predecessorEdges': outputs.predecessorEdges},
        {strictAlignedBindings: true}
      );
    }
    validateDisjointWritableViews(id, this.getStatusDestinations(), {strictAlignedBindings: true});
    validateGraphViewsBelongToGraph(id, sources.buffer.graph, [
      ...Object.values(inputs),
      ...Object.values(destinations)
    ]);
    // One published segmented minimum per distance phase. The distance and path gates share
    // a round budget value but advance independently.
    this.estimatedCommandNodeCount =
      sources.length === 0
        ? 1
        : edgeCount === 0 || maximumIterations === 0
          ? 7
          : 9 + 8 * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, nodeCount, edgeCount, maximumIterations} = this;
    const views = {...this.getInputs(), ...this.getDestinations()};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    // The empty batch only binds its status destinations. Other views still belong to the graph
    // and can include zero-length slices at the end of their buffers.
    validateNetworkOptimizationBindings(
      graph,
      id,
      props.sources.length === 0 ? this.getStatusDestinations() : views
    );
    if (props.sources.length > 0) {
      for (const [name, words] of Object.entries(
        getDeltaSteppingRoutingScratchLengths(nodeCount, edgeCount, props.sources.length)
      )) {
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          words * Uint32Array.BYTES_PER_ELEMENT,
          'reduce topology size or source batch size'
        );
      }
    }
    return getDeltaSteppingRoutingNodes(graph, id, props, nodeCount, edgeCount, maximumIterations);
  }

  private getInputs() {
    const {topology, sources, parameters} = this.props;
    return {
      'topology.offsets': topology.offsets,
      'topology.neighbors': topology.neighbors,
      'topology.weights': topology.weights,
      sources,
      parameters
    };
  }

  private getDestinations() {
    const {costs, predecessorEdges, routingStatus} = this.props.output;
    return {
      'output.costs': costs,
      'output.predecessorEdges': predecessorEdges,
      'output.routingStatus': routingStatus,
      ...this.getStatusDestinations()
    };
  }

  private getStatusDestinations() {
    const {status} = this.props.output;
    return Object.fromEntries(
      DELTA_STEPPING_STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
  }
}
