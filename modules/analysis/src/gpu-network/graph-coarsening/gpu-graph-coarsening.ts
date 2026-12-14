// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getGraphCoarseningNodes} from './graph-coarsening-nodes';
import {
  GPU_GRAPH_COARSENING_DEFAULT_MATCHING_ITERATIONS,
  GPU_GRAPH_COARSENING_MAXIMUM_EDGE_CAPACITY,
  GPU_GRAPH_COARSENING_MAXIMUM_ITERATIONS,
  GPU_GRAPH_COARSENING_MAXIMUM_MATCHING_ITERATIONS,
  GPU_GRAPH_COARSENING_MAXIMUM_NODE_COUNT,
  GRAPH_COARSENING_STATUS_FIELDS,
  getGPUGraphCoarseningParameterValues,
  type GPUGraphCoarseningLevel,
  type GPUGraphCoarseningProps
} from './graph-coarsening-parameters';

// Includes the final label scan, quotient primitives and their predicate dispatches.
const MAXIMUM_COMMAND_NODES_PER_LEVEL = 320;
// Seven local passes and a scan of at most five passes, each with a predicate dispatch.
const MAXIMUM_COMMAND_NODES_PER_MATCHING_ITERATION = 20;

type PackedViews = Record<string, GraphDataView | undefined>;

/**
 * Builds a hierarchy of deterministic heavy-edge contractions. Unmatched nodes propose to
 * unmatched neighbors over reciprocal arcs, ranking pairs by the largest affinity in either
 * direction and then by smaller neighbor ID. Each level repeats until maximality or the target.
 * A target-clipped round keeps pairs in ascending order of their larger endpoint. The smaller
 * endpoint represents each accepted pair. An exhausted matching budget withholds that level.
 *
 * Each aggregate is strongly connected by construction. A directed path exists between two
 * original vertices exactly when their quotient nodes are connected by a directed path (including
 * the length-zero quotient path). Shortest path with edgeMinimum is a lower bound. For an upper
 * bound, choose any directed quotient path, sum its edgeMaximum values, and add the
 * diameterUpperBound for each visited node, including both endpoints (once for a zero-edge path).
 * Sum these bounds with sufficient precision or outward rounding. Use summed affinity for
 * matching and the original cost extrema for distance bounds.
 *
 * Compile-time: the iteration budget, view layouts and optional input presence. Per-frame:
 * input topology, node weights and an optional caller-written target parameter word. A host
 * target initializes the same one-word layout through a graph-owned parameter upload.
 */
export class GPUGraphCoarsening implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUGraphCoarseningProps>;
  readonly nodeCount: number;
  readonly edgeCapacity: number;
  readonly maximumMatchingIterations: number;
  readonly estimatedCommandNodeCount: number;

  private readonly inputs: PackedViews;
  private readonly outputs: PackedViews;
  private readonly targetParameter: Uint32Array | GraphDataView<'uint32'>;

  constructor(input: GPUGraphCoarseningProps) {
    const snapshot = captureConstructionFields(input, [
      'id',
      'topology',
      'nodeWeights',
      'targetNodeCount',
      'maximumIterations',
      'maximumMatchingIterations',
      'output'
    ]);
    const id = snapshot.id ?? 'graph-coarsening';
    this.id = id;
    validateRequirement(id, Boolean(snapshot.topology), 'topology must supply CSR views');
    const topology = captureConstructionFields(snapshot.topology, [
      'offsets',
      'neighbors',
      'weights'
    ]);
    const {nodeCount, edgeCount} = validateGPUNetworkTopology(id, topology);
    validateCapacity(
      id,
      'topology node count',
      nodeCount,
      1,
      GPU_GRAPH_COARSENING_MAXIMUM_NODE_COUNT
    );
    validateCapacity(
      id,
      'topology.neighbors.length',
      edgeCount,
      0,
      GPU_GRAPH_COARSENING_MAXIMUM_EDGE_CAPACITY
    );
    this.nodeCount = nodeCount;
    this.edgeCapacity = edgeCount;

    validateCapacity(
      id,
      'maximumIterations',
      snapshot.maximumIterations,
      0,
      GPU_GRAPH_COARSENING_MAXIMUM_ITERATIONS
    );
    this.maximumMatchingIterations =
      snapshot.maximumMatchingIterations ?? GPU_GRAPH_COARSENING_DEFAULT_MATCHING_ITERATIONS;
    validateCapacity(
      id,
      'maximumMatchingIterations',
      this.maximumMatchingIterations,
      1,
      GPU_GRAPH_COARSENING_MAXIMUM_MATCHING_ITERATIONS
    );
    if (snapshot.nodeWeights !== undefined) {
      validateRows(id, 'nodeWeights', snapshot.nodeWeights, 'float32', nodeCount);
    }
    if (typeof snapshot.targetNodeCount === 'number') {
      this.targetParameter = getGPUGraphCoarseningParameterValues(
        id,
        snapshot.targetNodeCount,
        nodeCount
      );
    } else {
      validateRows(id, 'targetNodeCount', snapshot.targetNodeCount, 'uint32', 1);
      this.targetParameter = snapshot.targetNodeCount;
    }

    validateRequirement(id, Boolean(snapshot.output), 'output must supply levels and status');
    const output = captureConstructionFields(snapshot.output, ['levels', 'status']);
    validateRequirement(id, Array.isArray(output.levels), 'output.levels must be an array');
    validateCapacity(
      id,
      'output.levels.length',
      output.levels.length,
      snapshot.maximumIterations,
      snapshot.maximumIterations
    );
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must supply all seven scalar views'
    );
    const status = captureWritableStatusFields(id, output.status, GRAPH_COARSENING_STATUS_FIELDS);
    const outputs: PackedViews = {};
    for (const name of GRAPH_COARSENING_STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateRows(id, path, status[name], 'uint32', 1);
      outputs[path] = status[name];
    }

    const sourceLevels = output.levels;
    const levels = Array.from({length: snapshot.maximumIterations}, (_, index) => {
      const level: GPUGraphCoarseningLevel = sourceLevels[index];
      const path = `output.levels[${index}]`;
      validateRequirement(id, Boolean(level), `${path} must supply the level views`);
      const fields = captureConstructionFields(level, [
        'topology',
        'nodeMask',
        'fineToCoarse',
        'nodeWeights',
        'edgeMinimum',
        'edgeMaximum',
        'diameterUpperBound',
        'nodeCount',
        'edgeCount'
      ]);
      validateRequirement(id, Boolean(fields.topology), `${path}.topology must supply CSR views`);
      const levelTopology = captureConstructionFields(fields.topology, [
        'offsets',
        'neighbors',
        'weights'
      ]);
      for (const [name, view, format, length] of [
        ['topology.offsets', levelTopology.offsets, 'uint32', nodeCount + 1],
        ['topology.neighbors', levelTopology.neighbors, 'uint32', edgeCount],
        ['topology.weights', levelTopology.weights, 'float32', edgeCount],
        ['nodeMask', fields.nodeMask, 'uint32', nodeCount],
        ['fineToCoarse', fields.fineToCoarse, 'uint32', nodeCount],
        ['nodeWeights', fields.nodeWeights, 'float32', nodeCount],
        ['edgeMinimum', fields.edgeMinimum, 'float32', edgeCount],
        ['edgeMaximum', fields.edgeMaximum, 'float32', edgeCount],
        ['diameterUpperBound', fields.diameterUpperBound, 'float32', nodeCount],
        ['nodeCount', fields.nodeCount, 'uint32', 1],
        ['edgeCount', fields.edgeCount, 'uint32', 1]
      ] as const) {
        validateRows(id, `${path}.${name}`, view, format, length);
        outputs[`${path}.${name}`] = view;
      }
      return Object.freeze({...fields, topology: levelTopology});
    });
    validateCapacity(id, 'output.levels.length', sourceLevels.length, levels.length, levels.length);

    const inputs: PackedViews = {
      'topology.offsets': topology.offsets,
      'topology.neighbors': topology.neighbors,
      'topology.weights': topology.weights,
      nodeWeights: snapshot.nodeWeights,
      targetNodeCount:
        typeof snapshot.targetNodeCount === 'number' ? undefined : snapshot.targetNodeCount
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const writableBuffers = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [path, view] of Object.entries(outputs)) {
      if (view === undefined) continue;
      const buffer = getGraphViewBufferIdentity(view);
      const other = writableBuffers.get(buffer);
      validateRequirement(
        id,
        other === undefined,
        `${path} must use a distinct buffer from ${other}`
      );
      writableBuffers.set(buffer, path);
    }

    this.inputs = inputs;
    this.outputs = outputs;
    this.props = Object.freeze({
      ...snapshot,
      topology,
      output: Object.freeze({levels: Object.freeze(levels), status})
    });
    this.estimatedCommandNodeCount =
      10 +
      (MAXIMUM_COMMAND_NODES_PER_LEVEL +
        MAXIMUM_COMMAND_NODES_PER_MATCHING_ITERATION * this.maximumMatchingIterations) *
        levels.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = {...this.inputs, ...this.outputs};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    validateGraphChunkBindingRanges(
      graph,
      this.id,
      Object.fromEntries(Object.entries(views).filter(([, view]) => view && view.length > 0))
    );
    for (const [name, view] of Object.entries(views)) {
      if (!view) continue;
      validateMaximumCount(
        this.id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        graph.device.limits.maxBufferSize
      );
    }
    // The quotient's ten-word group accumulator dominates node scratch; the two-word bounds and
    // quotient weight accumulators dominate slot scratch, including the published radix histogram.
    const usesQuotient = this.props.maximumIterations > 0 && this.edgeCapacity > 0;
    const scratchByteLength = usesQuotient
      ? Math.max(this.nodeCount * 40, this.edgeCapacity * 8, 64)
      : 32;
    validateMaximumCount(
      this.id,
      'scratch byteLength',
      scratchByteLength,
      graph.device.limits.maxBufferSize
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'scratch',
      scratchByteLength,
      'reduce the node or slot capacity'
    );
    const minimumBindings = 8;
    validateRequirement(
      this.id,
      graph.device.limits.maxStorageBuffersPerShaderStage >= minimumBindings,
      `device.maxStorageBuffersPerShaderStage must be at least ${minimumBindings}`
    );
    if (usesQuotient) {
      validateRequirement(
        this.id,
        Math.min(
          graph.device.limits.maxComputeWorkgroupSizeX,
          graph.device.limits.maxComputeInvocationsPerWorkgroup
        ) >= 256,
        'device workgroup limits must support 256 invocations in X for quotient sort and scan'
      );
    }
    return getGraphCoarseningNodes(graph, this, this.targetParameter);
  }
}

function validateRows(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'float32',
  length: number
): void {
  validateRequirement(
    id,
    view != null,
    `${name} must be a packed ${format} view with ${length} rows`
  );
  validateSinglePackedView(view, [format], {id, contributor: 'GPUGraphCoarsening'}, name);
  validateCapacity(id, `${name}.length`, view.length, length, length);
}
