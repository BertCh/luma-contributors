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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkWritableViews
} from '../../network-view-utils';
import {
  getStreetSimplificationNodes,
  STREET_SIMPLIFICATION_OPERATION
} from './street-simplification-nodes';
import {
  MAXIMUM_STREET_EDGE_COUNT,
  MAXIMUM_STREET_NODE_COUNT,
  STREET_SCAN_COMMAND_NODE_ALLOWANCE
} from './street-simplification-parameters';

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'] as const;

export type GPUStreetSimplificationOutput = Pick<GPUCompactOutput, 'ids'> & {
  /** Original endpoint node rows, in chain orientation. Rows can have two identical endpoints. */
  chainNodes: GraphDataView<'uint32x2'>;
  /**
   * Forward and reverse float32 tree sums. Positive infinity marks a closed direction.
   * Use the original graph via routingSource to preserve edge-by-edge routing results.
   */
  chainCosts: GraphDataView<'float32x2'>;
  /** Outward XY terminal displacements (start x/y, end x/y). A zero vector is undefined. */
  endpointBearings: GraphDataView<'float32x4'>;
  /** CSR provenance offsets, with the initialized prefix ending at chainOffsets[status.count]. */
  chainOffsets: GraphDataView<'uint32'>;
  /** Application IDs of the physical edges in chain order. */
  sourceEdgeIds: GraphDataView<'uint32'>;
  /** Original physical edge rows in chain order. */
  sourceEdgeRows: GraphDataView<'uint32'>;
  /** Zero follows the source row's endpoint order, and one reverses it. */
  sourceEdgeDirections: GraphDataView<'uint32'>;
  /**
   * count clamps requiredCount to ids.length. invalidCount counts rejected physical edges.
   * complete certifies that all supplied edges were accepted and all chains were delivered.
   * Only the published chain and provenance prefixes are defined.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

export type GPUStreetSimplificationProps = {
  id?: string;
  /** One row per physical edge, including two-way edges only once. */
  edgeNodes: GraphDataView<'uint32x2'>;
  /** One application ID per edge; 0xffffffff is reserved. IDs may repeat. */
  edgeIds: GraphDataView<'uint32'>;
  /** Forward and reverse costs in edgeNodes order; positive infinity closes one direction. */
  weights: GraphDataView<'float32x2'>;
  /** XY in one planar native frame. */
  nodePositions: GraphDataView<'float32x2'>;
  spatialContext?: GPUSpatialContext;
  /** Optional per-node flags. Nonzero keeps the node as a chain endpoint or isolated node. */
  preservedNodes?: GraphDataView<'uint32'>;
  /** ids store the canonical outward half-edge (2 * source row, plus 1 if reversed). */
  output: GPUStreetSimplificationOutput;
};

/**
 * Contracts degree-two nodes whose two distinct physical links continue in matching directions.
 * Parallel links to the same neighbor, self-loops and explicitly preserved nodes are barriers.
 * A pure cycle keeps its lowest node row as the anchor of a single loop. Other chains retain
 * their original endpoint node IDs. Isolated nodes keep their original IDs outside the edge list.
 *
 * Contraction preserves directed reachability between retained nodes on a complete result.
 * Chain costs are float32 tree sums. Rounding per original edge can change costs and the
 * winning route. To reproduce the original router's results, route on the original graph with
 * its original edge order and costs. routingSource keeps the original physical edge views
 * for that handoff. Bearings use the nearest usable straight source segment in each outward
 * direction, skipping coincident segments. An all-coincident chain has zero bearing vectors.
 *
 * Compile-time: view extents, optional preservedNodes, spatialContext. Per-frame: view contents.
 * Costs are zero, normal nonnegative float32 up to 2^95, or positive infinity for a closed
 * direction. Each edge needs at least one open direction. Each XY component must be zero or have
 * magnitude in [2^-103, 2^120]. This keeps every nonzero component difference normal in float32.
 * Invalid edges are excluded before counting incidences. Use complete before consuming the result
 * as the entire input network. Caller-owned output buffers are separate from input buffers.
 */
export class GPUStreetSimplification implements GPUCommandNodeProducer {
  readonly id: string;
  /** Shape-derived budget per doubling stage. Each stage spans every edge by this round. */
  readonly maximumIterations: number;
  /** Upper bound including both published GPUScan hierarchies. */
  readonly estimatedCommandNodeCount: number;
  /** Original, unfiltered input views and node count for edge-by-edge routing. */
  readonly routingSource: Readonly<
    Pick<GPUStreetSimplificationProps, 'edgeNodes' | 'edgeIds' | 'weights'> & {nodeCount: number}
  >;
  private readonly props: GPUStreetSimplificationProps;

  constructor(props: GPUStreetSimplificationProps) {
    const {output, ...inputs} = captureConstructionFields(props, [
      'id',
      'edgeNodes',
      'edgeIds',
      'weights',
      'nodePositions',
      'spatialContext',
      'preservedNodes',
      'output'
    ]);
    this.id = inputs.id ?? 'street-simplification';
    const {id} = this;
    validateRequirement(id, Boolean(output), 'output is required');
    const {status, ...columns} = captureConstructionFields(output, [
      'ids',
      'chainNodes',
      'chainCosts',
      'endpointBearings',
      'chainOffsets',
      'sourceEdgeIds',
      'sourceEdgeRows',
      'sourceEdgeDirections',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status is required');
    const captured = {
      ...inputs,
      spatialContext: resolveGPUSpatialContext(`${id} spatialContext`, inputs.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      }),
      output: {...columns, status: captureWritableStatusFields(id, status, STATUS_FIELDS)}
    };
    const identity = {id, contributor: STREET_SIMPLIFICATION_OPERATION};
    for (const [path, view, format] of [
      ['edgeNodes', captured.edgeNodes, 'uint32x2'],
      ['edgeIds', captured.edgeIds, 'uint32'],
      ['weights', captured.weights, 'float32x2'],
      ['nodePositions', captured.nodePositions, 'float32x2'],
      ['output.ids', columns.ids, 'uint32'],
      ['output.chainNodes', columns.chainNodes, 'uint32x2'],
      ['output.chainCosts', columns.chainCosts, 'float32x2'],
      ['output.endpointBearings', columns.endpointBearings, 'float32x4'],
      ['output.chainOffsets', columns.chainOffsets, 'uint32'],
      ['output.sourceEdgeIds', columns.sourceEdgeIds, 'uint32'],
      ['output.sourceEdgeRows', columns.sourceEdgeRows, 'uint32'],
      ['output.sourceEdgeDirections', columns.sourceEdgeDirections, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, path);
    }
    const edgeCount = captured.edgeNodes.length;
    const nodeCount = captured.nodePositions.length;
    const chainCapacity = columns.ids.length;
    validateCapacity(id, 'edgeNodes rows', edgeCount, 0, MAXIMUM_STREET_EDGE_COUNT);
    validateCapacity(
      id,
      'nodePositions rows',
      nodeCount,
      edgeCount === 0 ? 0 : 1,
      MAXIMUM_STREET_NODE_COUNT
    );
    validateCapacity(id, 'output.ids rows', chainCapacity, 0, MAXIMUM_STREET_EDGE_COUNT);
    validateViewLength(id, 'edgeIds', captured.edgeIds, edgeCount);
    validateViewLength(id, 'weights', captured.weights, edgeCount);
    if (captured.preservedNodes !== undefined) {
      validateSinglePackedView(captured.preservedNodes, ['uint32'], identity, 'preservedNodes');
      validateViewLength(id, 'preservedNodes', captured.preservedNodes, nodeCount);
    }
    validateViewLength(id, 'output.chainNodes', columns.chainNodes, chainCapacity);
    validateViewLength(id, 'output.chainCosts', columns.chainCosts, chainCapacity);
    validateViewLength(id, 'output.endpointBearings', columns.endpointBearings, chainCapacity);
    validateViewLength(id, 'output.chainOffsets', columns.chainOffsets, chainCapacity + 1);
    validateViewLength(id, 'output.sourceEdgeIds', columns.sourceEdgeIds, edgeCount);
    validateViewLength(id, 'output.sourceEdgeRows', columns.sourceEdgeRows, edgeCount);
    validateViewLength(id, 'output.sourceEdgeDirections', columns.sourceEdgeDirections, edgeCount);
    for (const field of STATUS_FIELDS) {
      const path = `output.status.${field}`;
      const view = captured.output.status[field];
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }
    const {invalidCount, ...publishedStatus} = captured.output.status;
    const {chainOffsets, ids, chainNodes, chainCosts, endpointBearings} = columns;
    const {sourceEdgeIds, sourceEdgeRows, sourceEdgeDirections} = columns;
    validateNetworkWritableViews(
      id,
      captured.output,
      edgeCount === 0
        ? [{outputs: {chainOffsets, ...captured.output.status}}]
        : [
            {outputs: {invalidCount}},
            ...(chainCapacity > 0
              ? [
                  {outputs: {ids, chainNodes, chainCosts}},
                  {outputs: {endpointBearings, chainOffsets}},
                  {outputs: {sourceEdgeIds, sourceEdgeRows, sourceEdgeDirections}}
                ]
              : []),
            {inputs: {invalidCount}, outputs: {chainOffsets, ...publishedStatus}}
          ]
    );
    validateNetworkOutputsDisjointFromInputs(
      id,
      [...Object.values(columns), ...Object.values(captured.output.status)],
      [
        captured.edgeNodes,
        captured.edgeIds,
        captured.weights,
        captured.nodePositions,
        captured.preservedNodes
      ]
    );

    this.maximumIterations = Math.ceil(Math.log2(Math.max(1, edgeCount)));
    // Eleven setup/publication commands, two three-command setups, and up to three per round
    // in each stage. Each stage omits its final gate update.
    this.estimatedCommandNodeCount =
      edgeCount === 0
        ? 1
        : 17 + 6 * this.maximumIterations + 2 * STREET_SCAN_COMMAND_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.routingSource = Object.freeze({
      edgeNodes: captured.edgeNodes,
      edgeIds: captured.edgeIds,
      weights: captured.weights,
      nodeCount
    });
    this.props = captured;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getStreetSimplificationNodes(graph, this.id, this.props, this.maximumIterations);
  }
}
