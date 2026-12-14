// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getGPUNetworkTopologyViews,
  validateGPUNetworkTopology,
  type GPUNetworkAdjacency,
  type GPUNetworkTopology
} from '../../analysis-core/contracts/network-topology';
import {
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/analysis-validation-error';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getNetworkPhysicalBuffer, validateNetworkViewBindings} from '../network-view-utils';
import {getDenseTraversalAdapterKernel} from './network-traversal-adapter-wgsl';

const OPERATION = 'GPUNetworkTraversalAdapter';

/** Largest dense dimension whose square (the terminal CSR offset) fits in uint32. */
export const GPU_NETWORK_TRAVERSAL_ADAPTER_MAXIMUM_DENSE_NODE_COUNT = 65_535;

/** Caller-owned dense conversion destinations, with one stable edge slot per matrix cell. */
export type GPUNetworkTraversalAdapterOutput = Pick<
  GPUNetworkTopology,
  'offsets' | 'neighbors' | 'weights'
>;

/** Shape and mode are compile-time. View contents are read or rewritten on every submission. */
export type GPUNetworkTraversalAdapterProps = {id?: string} & (
  | {
      kind: 'csr';
      /**
       * Complete caller CSR with monotonic offsets, starting at zero and ending within slot
       * capacity. Use a consumer that retains producer status for status-bearing inputs.
       */
      topology: GPUNetworkAdjacency & {status?: never};
      /** Supply a caller-owned unit-weight column exactly when `topology.weights` is absent. */
      output?: Pick<GPUNetworkTraversalAdapterOutput, 'weights'>;
    }
  | {
      kind: 'dense';
      nodeCount: number;
      /**
       * Packed row-major directed adjacency. A nonzero uint32 cell is a unit-cost edge.
       * A finite nonnegative float32 cell is an edge with that cost, including zero.
       * Negative or nonfinite float32 cells denote absent edges.
       */
      adjacency: GraphDataView<'uint32' | 'float32'>;
      /** Exactly `nodeCount + 1` offsets and `nodeCount²` neighbors and weights. */
      output: GPUNetworkTraversalAdapterOutput;
    }
);

/**
 * Adapts caller-supplied graphs to the directed CSR read by network traversals. Use the adapter
 * itself as `topology`. Add the adapter once before adding its consumers to the same graph.
 * CSR views are validated and borrowed by identity, including any supplied weight column.
 * Unweighted CSR fills a caller-owned unit-weight column without changing nodes or slots.
 *
 * A dense cell at `[source, destination]` maps to slot `source * nodeCount + destination`.
 * Missing cells publish destination `0xffffffff` and cost `+Infinity`. Loops retain their slots.
 * The fixed output shape preserves every cell and needs no capacity or iteration status.
 * Dense conversion takes one pass, no scratch, and `O(nodeCount²)` storage and work. The device's
 * storage binding limits usually impose a smaller maximum than the uint32 offset bound.
 * CSR validation checks view metadata and shared graph ownership at construction. The caller
 * guarantees the offset contents. Status-bearing CSR requires a status-aware consumer.
 */
export class GPUNetworkTraversalAdapter implements GPUCommandNodeProducer, GPUNetworkTopology {
  readonly id: string;
  readonly offsets: GraphDataView<'uint32'>;
  readonly neighbors: GraphDataView<'uint32'>;
  readonly weights: GraphDataView<'float32'>;
  readonly nodePositions?: GraphDataView<'float32x2'>;

  private readonly adjacency?: GraphDataView<'uint32' | 'float32'>;
  private readonly fillsUnitWeights: boolean = false;

  constructor(props: GPUNetworkTraversalAdapterProps) {
    const {id = 'network-traversal-adapter', kind} = props;
    const identity = {id, contributor: OPERATION};
    this.id = id;
    validateOption(identity, 'kind', kind, ['csr', 'dense']);
    if (kind === 'csr') {
      const {topology, output} = props;
      validateRequirement(identity, Boolean(topology), 'topology must supply CSR views');
      validateRequirement(
        identity,
        topology.status === undefined,
        'topology.status requires a traversal handoff that preserves producer status'
      );
      const snapshot = captureConstructionFields(topology, [
        'offsets',
        'neighbors',
        'weights',
        'nodePositions'
      ]);
      validateGPUNetworkTopology(id, snapshot);
      if (snapshot.weights) {
        validateRequirement(
          identity,
          !output,
          'output.weights requires topology.weights to be omitted'
        );
        this.weights = snapshot.weights;
      } else {
        validateRequirement(
          identity,
          output != null,
          'output.weights is required without topology.weights'
        );
        const {weights} = captureConstructionFields(output, ['weights']);
        validateSinglePackedView(weights, ['float32'], identity, 'output.weights');
        validateViewLength(identity, 'output.weights', weights, snapshot.neighbors.length);
        // The fill binds only weights. Compare logical writes with each input separately so
        // overlapping read-only inputs and harmless aligned binding prefixes remain admissible.
        for (const path of ['offsets', 'neighbors', 'nodePositions'] as const) {
          validateDisjointWritableViews(
            id,
            {'output.weights': weights, [`topology.${path}`]: snapshot[path]},
            {separateDispatches: true}
          );
        }
        this.weights = weights;
        this.fillsUnitWeights = true;
      }
      this.offsets = snapshot.offsets;
      this.neighbors = snapshot.neighbors;
      this.nodePositions = snapshot.nodePositions;
      const owner = this.offsets.buffer.graph;
      validateRequirement(
        identity,
        getGPUNetworkTopologyViews(this).every(view => !view || view.buffer.graph === owner),
        'topology views and output.weights must belong to the same graph'
      );
      return;
    }

    const {adjacency, nodeCount, output} = props;
    validateRequirement(
      identity,
      Boolean(output),
      'output must supply offsets, neighbors and weights'
    );
    const {offsets, neighbors, weights} = captureConstructionFields(output, [
      'offsets',
      'neighbors',
      'weights'
    ]);
    validateCapacity(
      identity,
      'nodeCount',
      nodeCount,
      1,
      GPU_NETWORK_TRAVERSAL_ADAPTER_MAXIMUM_DENSE_NODE_COUNT
    );
    const slotCount = nodeCount * nodeCount;
    validateSinglePackedView(adjacency, ['uint32', 'float32'], identity, 'adjacency');
    validateSinglePackedView(offsets, ['uint32'], identity, 'output.offsets');
    validateSinglePackedView(neighbors, ['uint32'], identity, 'output.neighbors');
    validateSinglePackedView(weights, ['float32'], identity, 'output.weights');
    validateViewLength(identity, 'adjacency', adjacency, slotCount);
    validateViewLength(identity, 'output.offsets', offsets, nodeCount + 1);
    validateViewLength(identity, 'output.neighbors', neighbors, slotCount);
    validateViewLength(identity, 'output.weights', weights, slotCount);
    const adjacencyBuffer = getNetworkPhysicalBuffer(adjacency);
    for (const [name, view] of Object.entries({offsets, neighbors, weights})) {
      validateRequirement(
        identity,
        getNetworkPhysicalBuffer(view) !== adjacencyBuffer,
        `output.${name} must use a different buffer from adjacency`
      );
    }
    validateDisjointWritableViews(
      id,
      {'output.offsets': offsets, 'output.neighbors': neighbors, 'output.weights': weights},
      {strictAlignedBindings: true}
    );
    this.adjacency = adjacency;
    this.offsets = offsets;
    this.neighbors = neighbors;
    this.weights = weights;
  }

  /** Declares the dense conversion or unit-weight fill. Weighted CSR needs no nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, adjacency, offsets, neighbors, weights} = this;
    if (!adjacency) {
      validateNetworkViewBindings(id, graph, getGPUNetworkTopologyViews(this));
      if (!this.fillsUnitWeights || weights.length === 0) return [];
      return [
        createFillNode(graph, {
          id: `${id}-weights`,
          operation: OPERATION,
          view: weights,
          type: 'f32',
          value: '1.0'
        })
      ];
    }

    validateNetworkViewBindings(id, graph, [adjacency, offsets, neighbors, weights]);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-convert`,
        operation: OPERATION,
        variant: adjacency.format === 'uint32' ? 'unit-cost' : 'weighted',
        invocationCount: Math.max(offsets.length, neighbors.length),
        bindings: [
          {name: 'adjacency', view: adjacency, type: 'u32', access: 'read'},
          {name: 'offsets', view: offsets, type: 'u32', access: 'read_write'},
          {name: 'neighbors', view: neighbors, type: 'u32', access: 'read_write'},
          {name: 'weights', view: weights, type: 'u32', access: 'read_write'}
        ],
        ...getDenseTraversalAdapterKernel(offsets.length - 1, adjacency.format === 'float32')
      })
    ];
  }
}
