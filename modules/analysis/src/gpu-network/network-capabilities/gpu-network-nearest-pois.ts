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
  getGPUNetworkTopologyViews,
  validateGPUNetworkTopology,
  type GPUNetworkTopology
} from '../../analysis-core/contracts/network-topology';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkViewBindings,
  validateNetworkWritableViews
} from '../network-view-utils';
import {
  GPUNetworkReachability,
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS
} from '../network-reachability/index';
import {DEFAULT_LANE_EXPANDED_NODE_BUDGET} from '../network-accessibility/network-accessibility-lanes';
import {
  MAXIMUM_NEIGHBOR_COUNT,
  MAXIMUM_POI_COUNT,
  NETWORK_NEAREST_POIS_RANK_DECLARATIONS,
  NETWORK_NEAREST_POIS_RANK_WGSL,
  NETWORK_NEAREST_POIS_SEED_WGSL
} from './network-nearest-pois-kernels';

const OPERATION = 'GPUNetworkNearestPOIs';
const DEFAULT_MAXIMUM_ITERATIONS = 64;
const DEFAULT_LOCAL_ITERATIONS = 16;
/** Leaves room for a second frontier bank and a padded final query batch in u32 arithmetic. */
const MAXIMUM_INDEXED_ROWS = 0x7fffffff;
/** Batch cursor, accumulated round count, and accumulated convergence. */
const BATCH_STATE_WORD_COUNT = 3;

/** Caller-owned outputs. The slot for a query row and rank is `queryRow * neighborCount + rank`. */
export type GPUNetworkNearestPOIsOutput = {
  /** Original POI input row, or `0xffffffff` in an empty rank. */
  poiRows: GraphDataView<'uint32'>;
  /** Stable application ID, or `0xffffffff` in an empty rank. */
  poiIds: GraphDataView<'uint32'>;
  /** Directed travel cost, or positive infinity in an empty rank. */
  costs: GraphDataView<'float32'>;
  /** One in a populated rank. Check `status.converged` for a final ranking. */
  validity: GraphDataView<'uint32'>;
  /** Scalar flags cover all batches. `iterationCount` sums rounds with a nonempty frontier. */
  status: Required<GPUIterationStatusPort>;
};

export type GPUNetworkNearestPOIsProps = {
  /** Graph ID prefix, default `'network-nearest-pois'`. */
  id?: string;
  /** Directed CSR with non-negative travel weights. A path runs from a query node to a POI node. */
  topology: GPUNetworkTopology;
  /** One node per query row, at least one row. An out-of-range node gives an empty ranking. */
  queryNodes: GraphDataView<'uint32'>;
  /** One node per POI row, 1–64 rows. Out-of-range nodes are skipped. */
  poiNodes: GraphDataView<'uint32'>;
  /** One stable application ID per POI row. `0xffffffff` skips the row. Repeated IDs form one POI. */
  poiIds: GraphDataView<'uint32'>;
  /** Number of rank slots per query, 1–16. Defaults to 1. */
  neighborCount?: number;
  /** Queries searched together, 1 to `queryNodes.length`. Defaults to about a million expanded nodes. */
  laneCount?: number;
  /** Maximum traversal rounds per batch, 1–1024. Defaults to 64. */
  maximumIterations?: number;
  /** Hops chained in a traversal round, 1–64. Defaults to 16. */
  localIterations?: number;
  /** Optional per-frame one-word round budget, clamped to `maximumIterations`. */
  activeIterations?: GraphDataView<'uint32'>;
  output: GPUNetworkNearestPOIsOutput;
};

/**
 * Finds the nearest distinct POI identities by directed network cost. Among rows for the same ID,
 * the lowest cost wins, then the smallest input row. Ranks order by cost and then unsigned ID.
 * Zero-weight edges are traversable. Invalid targets and impassable weights follow reachability.
 * When any traversal hits its budget, the rankings are incumbents and can change with more rounds.
 *
 * Compile-time: view extents, `neighborCount`, `laneCount`, round and hop bounds, and optional views.
 * Per-frame: CSR contents, query nodes, POI nodes and IDs, and the optional active round word.
 */
export class GPUNetworkNearestPOIs implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUNetworkNearestPOIsProps;
  private readonly nodeCount: number;
  private readonly neighborCount: number;
  private readonly laneCount: number;
  private readonly batchCount: number;
  private readonly maximumIterations: number;
  private readonly localIterations: number;

  constructor(props: GPUNetworkNearestPOIsProps) {
    const {topology, output, ...fields} = captureConstructionFields(props, [
      'id',
      'topology',
      'queryNodes',
      'poiNodes',
      'poiIds',
      'neighborCount',
      'laneCount',
      'maximumIterations',
      'localIterations',
      'activeIterations',
      'output'
    ]);
    const id = fields.id ?? 'network-nearest-pois';
    validateRequirement(id, Boolean(topology), 'topology is required');
    validateRequirement(id, Boolean(output), 'output is required');
    const {status, ...outputViews} = captureConstructionFields(output, [
      'poiRows',
      'poiIds',
      'costs',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status is required');
    this.props = Object.freeze({
      ...fields,
      topology: captureConstructionFields(topology, [
        'offsets',
        'neighbors',
        'weights',
        'nodePositions'
      ]),
      output: Object.freeze({
        ...outputViews,
        status: captureWritableStatusFields(id, status, [
          'converged',
          'iterationLimitReached',
          'iterationCount'
        ])
      })
    });
    this.id = id;
    const captured = this.props;
    const {nodeCount, edgeCount} = validateGPUNetworkTopology(id, captured.topology, {
      weights: true
    });
    validateMaximumCount(id, 'topology.neighbors rows', edgeCount, MAXIMUM_INDEXED_ROWS);
    this.nodeCount = nodeCount;
    const identity = {id, contributor: OPERATION};
    for (const [name, view] of [
      ['queryNodes', captured.queryNodes],
      ['poiNodes', captured.poiNodes],
      ['poiIds', captured.poiIds]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], identity, name);
    }
    const queryCount = captured.queryNodes.length;
    validateCapacity(id, 'queryNodes rows', queryCount, 1, MAXIMUM_INDEXED_ROWS);
    validateCapacity(id, 'poiNodes rows', captured.poiNodes.length, 1, MAXIMUM_POI_COUNT);
    validateViewLength(id, 'poiIds', captured.poiIds, captured.poiNodes.length);
    this.neighborCount = captured.neighborCount ?? 1;
    validateCapacity(id, 'neighborCount', this.neighborCount, 1, MAXIMUM_NEIGHBOR_COUNT);
    const rankRowCount = queryCount * this.neighborCount;
    validateMaximumCount(id, 'queryNodes rows * neighborCount', rankRowCount, MAXIMUM_INDEXED_ROWS);
    this.laneCount =
      captured.laneCount ??
      Math.min(queryCount, Math.max(1, Math.floor(DEFAULT_LANE_EXPANDED_NODE_BUDGET / nodeCount)));
    validateCapacity(id, 'laneCount', this.laneCount, 1, queryCount);
    validateMaximumCount(
      id,
      'laneCount * nodeCount',
      this.laneCount * nodeCount,
      MAXIMUM_INDEXED_ROWS
    );
    this.maximumIterations = captured.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS
    );
    this.localIterations = captured.localIterations ?? DEFAULT_LOCAL_ITERATIONS;
    validateCapacity(
      id,
      'localIterations',
      this.localIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS
    );
    if (captured.activeIterations !== undefined) {
      validateSinglePackedView(captured.activeIterations, ['uint32'], identity, 'activeIterations');
      validateViewLength(id, 'activeIterations', captured.activeIterations, 1);
    }
    for (const [name, view, format] of [
      ['output.poiRows', captured.output.poiRows, 'uint32'],
      ['output.poiIds', captured.output.poiIds, 'uint32'],
      ['output.costs', captured.output.costs, 'float32'],
      ['output.validity', captured.output.validity, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, rankRowCount);
    }
    for (const name of ['converged', 'iterationCount', 'iterationLimitReached'] as const) {
      const view = captured.output.status[name];
      validateSinglePackedView(view, ['uint32'], identity, `output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    this.batchCount = Math.ceil(queryCount / this.laneCount);
    // Outer initialize/finalize; each batch seeds, traverses (init, seed, rounds, status), ranks,
    // and folds the batch status. The command upper bound also keeps the round sum within u32.
    this.estimatedCommandNodeCount = 2 + this.batchCount * (6 + this.maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    const {status: capturedStatus, ...capturedRanks} = captured.output;
    validateNetworkWritableViews(id, captured.output, [
      {outputs: capturedRanks},
      {outputs: capturedStatus}
    ]);
    validateNetworkOutputsDisjointFromInputs(
      id,
      getOutputViews(captured.output),
      getInputViews(captured)
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, nodeCount, laneCount, batchCount, maximumIterations, localIterations} = this;
    const {output} = props;
    const expandedNodeCount = laneCount * nodeCount;
    validateNetworkViewBindings(id, graph, [...getInputViews(props), ...getOutputViews(output)], {
      'reachability frontier': expandedNodeCount * 8,
      'lane costs': expandedNodeCount * 4,
      'lane seeds': laneCount * 4
    });
    const seeds = createTransientView(graph, `${id}-internal-seeds`, 'uint32', laneCount);
    const laneCosts = createTransientView(
      graph,
      `${id}-internal-lane-costs`,
      'float32',
      expandedNodeCount
    );
    const batchState = createTransientView(
      graph,
      `${id}-internal-batch-state`,
      'uint32',
      BATCH_STATE_WORD_COUNT
    );
    const batchConverged = createTransientView(
      graph,
      `${id}-internal-batch-converged`,
      'uint32',
      1
    );
    const batchHasSeed = createTransientView(graph, `${id}-internal-batch-has-seed`, 'uint32', 1);
    const batchIterationCount = createTransientView(
      graph,
      `${id}-internal-batch-iteration-count`,
      'uint32',
      1
    );
    const declarations = `const QUERY_COUNT: u32 = ${props.queryNodes.length}u;
const NODE_COUNT: u32 = ${nodeCount}u;`;
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode(graph, {
        id: `${id}-initialize`,
        operation: OPERATION,
        variant: 'initialize',
        bindings: [
          getWGSLKernelBinding('batchState', batchState, 'read_write'),
          getWGSLKernelBinding('batchHasSeed', batchHasSeed, 'read_write')
        ],
        invocationCount: 1,
        body: `batchState[batchStateOffset] = 0u;
  batchState[batchStateOffset + 1u] = 0u;
  batchState[batchStateOffset + 2u] = 1u;
  batchHasSeed[batchHasSeedOffset] = 0u;`
      })
    ];
    for (let batch = 0; batch < batchCount; batch++) {
      const batchId = `${id}-batch-${batch}`;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${batchId}-prepare-seeds`,
          operation: OPERATION,
          variant: 'prepare-seeds',
          bindings: [
            getWGSLKernelBinding('batchState', batchState),
            getWGSLKernelBinding('queryNodes', props.queryNodes),
            getWGSLKernelBinding('batchHasSeed', batchHasSeed, 'atomic'),
            getWGSLKernelBinding('seeds', seeds, 'read_write')
          ],
          invocationCount: laneCount,
          declarations,
          body: NETWORK_NEAREST_POIS_SEED_WGSL
        }),
        ...new GPUNetworkReachability({
          id: `${batchId}-reachability`,
          topology: props.topology,
          laneCount,
          startNodes: seeds,
          maximumIterations,
          localIterations,
          activeIterations: props.activeIterations,
          output: {
            costs: laneCosts,
            status: {converged: batchConverged, iterationCount: batchIterationCount}
          }
        }).getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${batchId}-rank`,
          operation: OPERATION,
          variant: 'rank',
          bindings: [
            getWGSLKernelBinding('batchState', batchState),
            getWGSLKernelBinding('poiNodes', props.poiNodes),
            getWGSLKernelBinding('poiIds', props.poiIds),
            getWGSLKernelBinding('laneCosts', laneCosts),
            getWGSLKernelBinding('nearestPoiRows', output.poiRows, 'read_write'),
            getWGSLKernelBinding('nearestPoiIds', output.poiIds, 'read_write'),
            getWGSLKernelBinding('nearestCosts', output.costs, 'read_write'),
            getWGSLKernelBinding('validity', output.validity, 'read_write')
          ],
          invocationCount: laneCount,
          declarations: `${declarations}\n${NETWORK_NEAREST_POIS_RANK_DECLARATIONS}`,
          constants: {POI_COUNT: props.poiNodes.length, NEIGHBOR_COUNT: this.neighborCount},
          body: NETWORK_NEAREST_POIS_RANK_WGSL
        }),
        createWGSLKernelNode(graph, {
          id: `${batchId}-advance`,
          operation: OPERATION,
          variant: 'advance',
          bindings: [
            getWGSLKernelBinding('batchState', batchState, 'read_write'),
            getWGSLKernelBinding('batchHasSeed', batchHasSeed, 'read_write'),
            getWGSLKernelBinding('batchConverged', batchConverged),
            getWGSLKernelBinding('batchIterationCount', batchIterationCount)
          ],
          invocationCount: 1,
          body: `batchState[batchStateOffset] += ${laneCount}u;
  // Reachability reports a minimum of one at a positive budget, even for an empty queue.
  if (batchHasSeed[batchHasSeedOffset] != 0u) {
    batchState[batchStateOffset + 1u] += batchIterationCount[batchIterationCountOffset];
  }
  batchState[batchStateOffset + 2u] &= batchConverged[batchConvergedOffset];
  batchHasSeed[batchHasSeedOffset] = 0u;`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: 'publish-status',
        bindings: [
          getWGSLKernelBinding('batchState', batchState),
          getWGSLKernelBinding('converged', output.status.converged, 'read_write'),
          getWGSLKernelBinding(
            'iterationLimitReached',
            output.status.iterationLimitReached,
            'read_write'
          ),
          getWGSLKernelBinding('iterationCount', output.status.iterationCount, 'read_write')
        ],
        invocationCount: 1,
        body: `let finished = batchState[batchStateOffset + 2u];
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - finished;
  iterationCount[iterationCountOffset] = batchState[batchStateOffset + 1u];`
      })
    );
    return nodes;
  }
}

function getInputViews(props: GPUNetworkNearestPOIsProps) {
  return [
    ...getGPUNetworkTopologyViews(props.topology),
    props.queryNodes,
    props.poiNodes,
    props.poiIds,
    props.activeIterations
  ];
}

function getOutputViews(output: GPUNetworkNearestPOIsOutput) {
  return [
    output.poiRows,
    output.poiIds,
    output.costs,
    output.validity,
    ...Object.values(output.status)
  ];
}
