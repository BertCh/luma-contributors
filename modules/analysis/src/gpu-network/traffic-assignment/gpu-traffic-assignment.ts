// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {validateGPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {FIXED_POINT_WORD_COUNT} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  alignElementCount,
  getSubView,
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkViewBindings,
  validateNetworkWritableViews
} from '../network-view-utils';
import {
  GPUNetworkReachability,
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS
} from '../network-reachability/index';
import {
  FRONTIER_DISPATCH_SLOT_WORDS,
  getFrontierPhaseLayout
} from '../network-reachability/network-frontier';
import {
  createTrafficAssignmentNodes,
  type TrafficAssignmentSearch
} from './traffic-assignment-kernels';
import {
  TRAFFIC_ASSIGNMENT_DEFAULT_LOCAL_ITERATIONS,
  TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT,
  TRAFFIC_ASSIGNMENT_ID,
  TRAFFIC_ASSIGNMENT_MAXIMUM_EDGE_COUNT,
  TRAFFIC_ASSIGNMENT_MAXIMUM_PATH_LENGTH,
  TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT,
  TRAFFIC_ASSIGNMENT_STATUS_FIELDS,
  type GPUTrafficAssignmentProps
} from './traffic-assignment-parameters';

const MAXIMUM_UINT32_COUNT = 0xffffffff;
const DEFAULT_MAXIMUM_ITERATIONS = 64;
const DEFAULT_MAXIMUM_TIE_ITERATIONS = 4;
const DEFAULT_MAXIMUM_PATH_LENGTH = 256;
/** Per origin: initialize, seed, five predecessor passes, two edge passes, finalize. */
const REACHABILITY_FIXED_NODE_COUNT = 10;
/** Clear scale, sums and overflow; decode values and publish status. */
const PUBLICATION_NODE_COUNT = 5;
/** Prepare, scale and load rows, plus the published literal-domain histogram's two nodes. */
const DEMAND_NODE_COUNT = 5;

/**
 * All-or-nothing fixed-cost loading of a sparse origin–destination table. Each positive demand
 * follows one shortest path. Ties use GPUNetworkReachability: smallest strictly cheaper tight
 * parent, otherwise the smallest tight parent one level closer on an equal-cost plateau. Between
 * parallel arcs from that parent, lowest passable cost wins, then lowest directed CSR edge slot.
 *
 * Volumes retain the network's edge-slot order. To use application edge IDs, keep the caller's
 * aligned ID column alongside the volumes. No per-OD path list is materialized.
 *
 * Compile-time: node, edge, origin and OD row counts; maximumIterations, maximumTieIterations,
 * localIterations and maximumPathLength. Per-frame: travel costs, topology contents, origin-node
 * mapping and OD columns. Each origin uses one independent GPU-gated reachability search. The
 * command budget and the aligned origin-by-node scratch restrict the supported network sizes.
 */
export class GPUTrafficAssignment implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTrafficAssignmentProps;
  private readonly nodeCount: number;
  private readonly edgeCount: number;
  private readonly searchOriginCount: number;
  private readonly searchStride: number;
  private readonly maximumIterations: number;
  private readonly maximumTieIterations: number;
  private readonly localIterations: number;
  private readonly maximumPathLength: number;

  constructor(originalProps: GPUTrafficAssignmentProps) {
    const id = originalProps.id ?? TRAFFIC_ASSIGNMENT_ID;
    const originalOutput = originalProps.output;
    validateRequirement(
      id,
      Boolean(originalOutput),
      'output must include the four volume views and status'
    );
    const originalStatus = originalOutput.status;
    validateRequirement(id, Boolean(originalStatus), 'output.status must include six scalar views');
    const topology = originalProps.topology;
    validateRequirement(
      id,
      Boolean(topology),
      'topology must include offsets, neighbors and weights'
    );
    const props = {
      ...captureConstructionFields(originalProps, [
        'originNodes',
        'origins',
        'destinations',
        'flows',
        'maximumIterations',
        'maximumTieIterations',
        'localIterations',
        'maximumPathLength'
      ]),
      topology: captureConstructionFields(topology, [
        'offsets',
        'neighbors',
        'weights',
        'nodePositions'
      ]),
      output: {
        ...captureConstructionFields(originalOutput, [
          'edgeVolumes',
          'totalLoadedDemand',
          'unreachableDemand',
          'unresolvedDemand'
        ]),
        status: captureWritableStatusFields(id, originalStatus, TRAFFIC_ASSIGNMENT_STATUS_FIELDS)
      }
    };
    this.id = id;
    this.props = props;
    const {output} = props;
    const {nodeCount, edgeCount} = validateGPUNetworkTopology(id, props.topology, {weights: true});
    for (const [name, view] of [
      ['originNodes', props.originNodes],
      ['origins', props.origins],
      ['destinations', props.destinations]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    }
    validateSinglePackedView(props.flows, ['float32'], `${id} flows`);
    this.nodeCount = nodeCount;
    this.edgeCount = edgeCount;
    const rowCount = props.flows.length;
    this.searchOriginCount = rowCount > 0 && edgeCount > 0 ? props.originNodes.length : 0;
    this.searchStride = alignElementCount(nodeCount);
    this.maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    this.maximumTieIterations = props.maximumTieIterations ?? DEFAULT_MAXIMUM_TIE_ITERATIONS;
    this.localIterations = props.localIterations ?? TRAFFIC_ASSIGNMENT_DEFAULT_LOCAL_ITERATIONS;
    this.maximumPathLength = props.maximumPathLength ?? DEFAULT_MAXIMUM_PATH_LENGTH;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumTieIterations',
      this.maximumTieIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS
    );
    validateCapacity(
      id,
      'localIterations',
      this.localIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumPathLength',
      this.maximumPathLength,
      0,
      TRAFFIC_ASSIGNMENT_MAXIMUM_PATH_LENGTH
    );
    validateCapacity(id, 'topology.offsets.length', props.topology.offsets.length, 2);
    validateCapacity(
      id,
      'flows.length',
      rowCount,
      0,
      Math.floor(MAXIMUM_UINT32_COUNT / TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT)
    );
    validateCapacity(
      id,
      'topology.neighbors.length',
      edgeCount,
      0,
      TRAFFIC_ASSIGNMENT_MAXIMUM_EDGE_COUNT
    );
    validateCapacity(id, 'originNodes.length', props.originNodes.length, rowCount > 0 ? 1 : 0);
    validateCapacity(
      id,
      'aligned topology rows × searched originNodes.length',
      this.searchStride * this.searchOriginCount,
      0,
      MAXIMUM_UINT32_COUNT
    );
    validateViewLength(id, 'origins', props.origins, rowCount, 'flows.length');
    validateViewLength(id, 'destinations', props.destinations, rowCount, 'flows.length');
    validateSinglePackedView(output.edgeVolumes, ['float32'], `${id} output.edgeVolumes`);
    validateViewLength(
      id,
      'output.edgeVolumes',
      output.edgeVolumes,
      edgeCount,
      'topology.neighbors.length'
    );
    for (const name of ['totalLoadedDemand', 'unreachableDemand', 'unresolvedDemand'] as const) {
      validateSinglePackedView(output[name], ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, output[name], 1);
    }
    for (const field of TRAFFIC_ASSIGNMENT_STATUS_FIELDS) {
      validateViewLength(id, `output.status.${field}`, output.status[field], 1);
      validateSinglePackedView(output.status[field], ['uint32'], `${id} output.status.${field}`);
    }
    const {status} = output;
    const volumes = this.boundVolumeViews();
    validateNetworkWritableViews(id, {...volumes, status}, [{outputs: volumes}, {outputs: status}]);
    // Publication can overwrite caller data even when this assignment never binds that input.
    const nonemptyInputs = this.inputViews(true).filter(
      view => view !== undefined && view.length > 0
    );
    validateNetworkOutputsDisjointFromInputs(
      id,
      [...Object.values(volumes), ...Object.values(status)],
      nonemptyInputs
    );

    this.estimatedCommandNodeCount =
      PUBLICATION_NODE_COUNT +
      (rowCount > 0 ? DEMAND_NODE_COUNT : 1) +
      (this.searchOriginCount > 0 ? 1 : 0) +
      this.searchOriginCount *
        (REACHABILITY_FIXED_NODE_COUNT + this.maximumIterations + this.maximumTieIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, nodeCount, searchStride, searchOriginCount} = this;
    const {output} = props;
    const {status, ...allVolumes} = output;
    const statusViews = Object.values(status);
    validateGraphViewsBelongToGraph(id, graph, [
      ...this.inputViews(true),
      ...Object.values(allVolumes),
      ...statusViews
    ]);
    const sumCells = this.edgeCount + TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT;
    const searchRows = searchStride * searchOriginCount;
    const costPhase = getFrontierPhaseLayout(this.maximumIterations);
    const tiePhase = getFrontierPhaseLayout(this.maximumTieIterations);
    validateNetworkViewBindings(
      id,
      graph,
      [...this.inputViews(false), ...Object.values(this.boundVolumeViews()), ...statusViews],
      {
        edgeAndDemandScales: sumCells * 4,
        edgeAndDemandSums: sumCells * FIXED_POINT_WORD_COUNT * 4,
        pathRows: props.flows.length * TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT * 4,
        originSearchColumns: searchRows * 4,
        originSearchFlags: searchOriginCount * 4,
        reachabilityFrontier: searchOriginCount > 0 ? nodeCount * 8 : 0,
        reachabilityControl:
          searchOriginCount > 0 ? (costPhase.controlWordCount + tiePhase.controlWordCount) * 4 : 0,
        reachabilityDispatch:
          searchOriginCount > 0
            ? (costPhase.dispatchSlotCount + tiePhase.dispatchSlotCount) *
              FRONTIER_DISPATCH_SLOT_WORDS *
              4
            : 0
      }
    );

    const nodes: GPUCommandNode<Parameters>[] = [];
    let search: TrafficAssignmentSearch | undefined;
    if (searchOriginCount > 0) {
      const {offsets, neighbors, weights} = props.topology;
      const topology = {offsets, neighbors, weights};
      const scratch = (name: string, length: number) =>
        createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
      const costs = createContributorTransientView(
        graph,
        `${id}-internal-costs`,
        'float32',
        searchRows
      );
      const parents = scratch('parents', searchRows);
      const parentEdges = scratch('parent-edges', searchRows);
      const converged = scratch('converged', searchOriginCount);
      search = {costs, parents, parentEdges, converged, stride: searchStride};

      for (let originRow = 0; originRow < searchOriginCount; originRow++) {
        const firstNode = originRow * searchStride;
        const reachability = new GPUNetworkReachability({
          id: `${id}-internal-search-${originRow}`,
          topology,
          startNodes: getSubView(graph, props.originNodes, originRow, 1),
          maximumIterations: this.maximumIterations,
          maximumTieIterations: this.maximumTieIterations,
          localIterations: this.localIterations,
          output: {
            costs: getSubView(graph, costs, firstNode, nodeCount),
            predecessors: getSubView(graph, parents, firstNode, nodeCount),
            predecessorEdges: getSubView(graph, parentEdges, firstNode, nodeCount),
            status: {converged: getSubView(graph, converged, originRow, 1)}
          }
        });
        nodes.push(...reachability.getCommandNodes(graph));
      }
    }
    nodes.push(
      ...createTrafficAssignmentNodes(graph, {
        id,
        props,
        nodeCount,
        edgeCount: this.edgeCount,
        maximumPathLength: Math.min(this.maximumPathLength, nodeCount - 1),
        search
      })
    );
    return nodes;
  }

  private inputViews(includeUnbound: boolean) {
    const {topology, originNodes, origins, destinations, flows} = this.props;
    return [
      ...(includeUnbound || this.searchOriginCount > 0
        ? [topology.offsets, topology.neighbors, topology.weights]
        : []),
      ...(includeUnbound ? [topology.nodePositions] : []),
      ...(includeUnbound || flows.length > 0 ? [originNodes, origins, destinations, flows] : [])
    ];
  }

  private boundVolumeViews() {
    const {edgeVolumes, totalLoadedDemand, unreachableDemand, unresolvedDemand} = this.props.output;
    return {
      edgeVolumes: this.edgeCount > 0 ? edgeVolumes : undefined,
      totalLoadedDemand,
      unreachableDemand,
      unresolvedDemand
    };
  }
}
