// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateNetworkViewBindings} from '../network-view-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCoreDefaultBuffer,
  getGPUNetworkTopologyViews,
  validateGPUNetworkTopology
} from '../../analysis-core/contracts/network-topology';
import {
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS,
  GPUNetworkReachability,
  type GPUNetworkReachabilityProps
} from '../network-reachability/gpu-network-reachability';
import {
  createFrontierState,
  FRONTIER_DISPATCH_SLOT_WORDS,
  getFrontierPhaseLayout,
  getFrontierPhaseMaximumStamp,
  type FrontierPhase
} from '../network-reachability/network-frontier';
import {
  createReachabilityPredecessorsNode,
  createReachabilityTieInitializeNode,
  createReachabilityTieLevelNode,
  createReachabilityTiePredecessorsNode,
  createReachabilityTieRootsNode,
  createReachabilityTieSeedNode
} from '../network-reachability/network-reachability-passes';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createServiceAreasFinalizeNode,
  createServiceAreasLabelFrontierSeedNode,
  createServiceAreasLabelInitializeNode,
  createServiceAreasLabelRoundNode,
  createServiceAreasLabelSeedNode,
  createServiceAreasTightEdgesNode
} from './network-service-areas-passes';

const DEFAULT_MAXIMUM_ITERATIONS = 64;
const DEFAULT_MAXIMUM_LABEL_ITERATIONS = 32;
const DEFAULT_MAXIMUM_TIE_ITERATIONS = 4;

/**
 * Properties for {@link GPUNetworkServiceAreas}.
 *
 * Compile-time: node and edge counts, facility capacity, `maximumIterations`, a numeric
 * `facilityCount`, and which optional views exist. Per-frame: the contents of the topology,
 * facilities, facility costs, a `facilityCount` view, `costLimit`, and `activeIterations`.
 */
export type GPUNetworkServiceAreasProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'network-service-areas'`. */
  id?: string;
  /**
   * Directed network. `neighbors` indices `>= nodeCount` are ignored; negative or NaN `weights` are
   * impassable. `offsets` must have `output.assignments.length + 1` rows. When supplied,
   * `status.complete` qualifies the result for the whole topology.
   */
  topology: GPUNetworkReachabilityProps['topology'];
  /**
   * Facility node indices; the facility ID is the row. Compile-time capacity, per-frame contents.
   * Out-of-range nodes are ignored.
   */
  facilities: GraphDataView<'uint32'>;
  /** Optional per-facility starting cost, for example handling time. Per-frame. Defaults to 0. */
  facilityCosts?: GraphDataView<'float32'>;
  /**
   * Optional active facility count; rows at or after it are ignored. A number is a compile-time
   * constant in `[0, facilities.length]`; a one-row view is read per frame. Defaults to every row.
   */
  facilityCount?: number | GraphDataView<'uint32'>;
  /** Optional one-row cost cutoff; nodes beyond it stay unassigned. Per-frame. */
  costLimit?: GraphDataView<'float32'>;
  /**
   * Compile-time round bound of the cost phase, 1 to `GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS`.
   * Defaults to 64.
   */
  maximumIterations?: number;
  /**
   * Compile-time round bound of the label phase, 1 to
   * `GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS`. Each round is one graph node. Defaults to
   * `min(maximumIterations, 32)`.
   */
  maximumLabelIterations?: number;
  /**
   * Hops one workgroup chains per round in both phases, 1 to 64. Defaults to 16. A round covers
   * about 0.7 of `localIterations` hops in practice, so a network whose longest shortest path has
   * `h` hops needs about `ceil(h / (0.7 * localIterations)) + 4` rounds, the same budget as
   * `GPUNetworkReachability`: size `maximumIterations` with `recommendReachabilityIterations`.
   */
  localIterations?: number;
  /**
   * Optional one-row per-frame round limit for each phase, clamped to the phase's compile-time
   * bound.
   */
  activeIterations?: GraphDataView<'uint32'>;
  /**
   * Compile-time rounds of the equal-cost level phase of `output.predecessors`, 1 to 1024.
   * Defaults to 4. A zero-weight plateau deeper than `maximumTieIterations * localIterations` hops
   * leaves its deepest nodes without a predecessor and clears `output.status.converged`.
   */
  maximumTieIterations?: number;
  /** Views the contributor writes. */
  output: GPUNetworkServiceAreasOutput;
};

/** Views written by {@link GPUNetworkServiceAreas}. */
export type GPUNetworkServiceAreasOutput = {
  /**
   * Per-node assigned facility row, or `GPU_NETWORK_REACHABILITY_NONE` when no facility reaches
   * the node. Its length defines the node count.
   */
  assignments: GraphDataView<'uint32'>;
  /**
   * Optional per-node minimum cost to the nearest facility, `+Infinity` when unassigned. A graph
   * transient is used when omitted.
   */
  costs?: GraphDataView<'float32'>;
  /**
   * Optional per-node shortest-path predecessor toward the assigned facility, or
   * `GPU_NETWORK_REACHABILITY_NONE` for facility nodes and unassigned nodes. It follows the
   * `GPUNetworkReachability` rule restricted to tight edges between nodes of the same assignment:
   * the smallest strictly cheaper same-label tight in-neighbor, or across equal-cost edges the
   * smallest same-label tight in-neighbor one level closer to such a node or to the facility.
   * Following predecessors from any node therefore always ends at the facility `assignments` names,
   * also on cost ties between facilities (review B-12).
   */
  predecessors?: GraphDataView<'uint32'>;
  /** Optional node count per facility row. Its length must equal `facilities.length`. */
  facilityNodeCounts?: GraphDataView<'uint32'>;
  /** Optional sum of node costs per facility row. Its length must equal `facilities.length`. */
  facilityCostSums?: GraphDataView<'float32'>;
  /** Optional GPU-written status words. */
  status?: {
    /** One when the supplied topology certificate is zero, otherwise zero. */
    inputIncomplete?: GraphDataView<'uint32'>;
    /** Optional one-row flag: 1 only when all requested phases reached a fixpoint, otherwise 0. */
    converged?: GraphDataView<'uint32'>;
    /**
     * Optional one-row complement of converged: 1 when cost, label or predecessor tie rounds
     * stopped before their fixpoint, including a zero activeIterations limit; otherwise 0.
     * May be requested without converged. Incumbent costs, assignments and parents are retained.
     */
    iterationLimitReached?: GraphDataView<'uint32'>;
  };
};

/**
 * Assigns every node of a directed CSR road network to its nearest facility ("Voronoi on the
 * network", the evaluation step of location-allocation), with per-facility node counts and total
 * cost served.
 *
 * Ties are broken deterministically: the smallest facility row reaching the node through
 * tight shortest-path edges wins.
 *
 * Design: two frontier phases rather than one packed (cost, facility) relaxation. Phase 1 composes
 * {@link GPUNetworkReachability} with the facilities as multi-source seeds and yields exact f32
 * costs plus the GPU convergence gate. Phase 2 propagates the minimum facility label over the
 * tight-edge subgraph with the same compact frontier rounds (atomic minimum, workgroup-chained
 * hops, no gate nodes), seeded from the facility nodes: an edge `u -> v` is tight when `costs[u] + weight == costs[v]` in f32
 * (zero-weight edges included, so zero-cost connectors keep their facility). The label fixpoint
 * is the smallest facility row whose label can propagate along tight edges, regardless of
 * atomic scheduling. A packed relaxation is not used because WGSL has no 64-bit atomics, so
 * packing cost and facility into one u32 would either quantize costs or cap the facility count.
 * Reachability predecessors are not used for labels because they pick the smallest node index
 * rather than facility row. Requested predecessors are resolved after labels, within that label.
 *
 * Per encoding, cost rounds (`maximumIterations`, default 64) and label rounds
 * (`maximumLabelIterations`, default min(maximumIterations, 32)) each accept 1..1024.
 * `activeIterations` clamps each of those phases separately; `localIterations` is 1..64
 * hops per workgroup per round (default 16). Optional predecessors add independent equal-cost
 * level rounds (`maximumTieIterations`, 1..1024, default 4), unaffected by `activeIterations`.
 * Optional scalar `converged`/`iterationLimitReached` cover all requested phases and facilities.
 * Stopped costs, labels, parents and facility summaries are incumbents, not a nearest-facility
 * certificate; an infinite cost or NONE assignment need not mean unreachable.
 * For certified inputs, check `topologyComplete` or the optional `output.status.inputIncomplete`
 * before using the service areas. Convergence describes the phases on the retained CSR.
 *
 * Every encoding recomputes from scratch and rewrites every output word; nothing is read back.
 *
 * @remarks Non-goals: capacity constraints, facility selection (p-median or coverage
 * optimization), turn penalties, and time-dependent costs. Facility costs and edge weights are
 * f32; assignments follow the f32 tight-edge rule.
 * With `output.predecessors`, tie levels and costs take `8 * nodeCount` bytes in one storage
 * binding. A separate binding for labels and weights takes `4 * (nodeCount + edgeCount)` bytes.
 * The combined node and stored edge count must therefore be at most 33,554,432 at construction.
 * Without predecessors, node and edge bindings are sized independently. Declaration also checks
 * both bindings against the actual device limit (134,217,728 bytes on the default device).
 */
export class GPUNetworkServiceAreas implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUNetworkServiceAreasProps;
  /** The input certificate by view identity. A zero qualifies all outputs as partial. */
  readonly topologyComplete?: GraphDataView<'uint32'>;
  /** Resolved compile-time round bound of the cost phase. */
  readonly maximumIterations: number;
  /** Resolved compile-time round bound of the label phase. */
  readonly maximumLabelIterations: number;
  /** Resolved hops chained per round. */
  readonly localIterations: number;
  /** Resolved rounds of the predecessor level phase. */
  readonly maximumTieIterations: number;

  /**
   * @throws If a view has the wrong format or length, an option is out of range, or an output
   * shares a buffer with another output or an input.
   */
  constructor(props: GPUNetworkServiceAreasProps) {
    props = snapshotServiceAreasProps(props);
    this.id = props.id ?? 'network-service-areas';
    this.props = props;
    this.maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    this.maximumLabelIterations =
      props.maximumLabelIterations ??
      Math.min(this.maximumIterations, DEFAULT_MAXIMUM_LABEL_ITERATIONS);
    this.localIterations = props.localIterations ?? 16;
    this.maximumTieIterations = props.maximumTieIterations ?? DEFAULT_MAXIMUM_TIE_ITERATIONS;
    const {id} = this;
    const {output} = props;
    const {nodeCount: networkNodeCount} = validateGPUNetworkTopology(id, props.topology, {
      weights: true
    });
    this.topologyComplete = props.topology.status?.complete;
    validateRequirement(
      id,
      props.topology.status === undefined || Boolean(this.topologyComplete),
      'topology.status.complete is required when topology.status is supplied'
    );
    for (const [name, view] of [
      ['topology.status.complete', this.topologyComplete],
      ['facilities', props.facilities],
      ['activeIterations', props.activeIterations],
      ['output.assignments', output.assignments],
      ['output.predecessors', output.predecessors],
      ['output.facilityNodeCounts', output.facilityNodeCounts],
      ['output.status.inputIncomplete', output.status?.inputIncomplete],
      ['output.status.converged', output.status?.converged],
      ['output.status.iterationLimitReached', output.status?.iterationLimitReached]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      }
    }
    if (typeof props.facilityCount === 'object') {
      validateSinglePackedView(props.facilityCount, ['uint32'], `${id} facilityCount`);
    }
    for (const [name, view] of [
      ['facilityCosts', props.facilityCosts],
      ['costLimit', props.costLimit],
      ['output.costs', output.costs],
      ['output.facilityCostSums', output.facilityCostSums]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} ${name}`);
      }
    }
    const nodeCount = output.assignments.length;
    if (nodeCount < 1) {
      throw new Error(`${id} output.assignments must contain at least one node`);
    }
    if (networkNodeCount !== nodeCount) {
      throw new Error(`${id} topology must contain one node per output.assignments row`);
    }
    if (output.predecessors) {
      const tieLabelsAndWeightsBytes = 4 * (nodeCount + props.topology.neighbors.length);
      validateRequirement(
        id,
        tieLabelsAndWeightsBytes <= GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
        `output.predecessors tieLabelsAndWeights needs ${tieLabelsAndWeightsBytes} bytes in one binding (limit ${GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE}); omit output.predecessors or reduce the topology size`,
        {
          code: 'INTEGER_RANGE',
          path: 'output.predecessors',
          received: tieLabelsAndWeightsBytes,
          expected: {
            maximum: GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
            source: 'GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE'
          }
        }
      );
    }
    if (props.facilityCosts && props.facilityCosts.length !== props.facilities.length) {
      throw new Error(`${id} facilityCosts length must equal facilities length`);
    }
    if (typeof props.facilityCount === 'number') {
      validateCapacity(id, 'facilityCount', props.facilityCount, 0, props.facilities.length);
    }
    for (const [name, view] of [
      ['output.facilityNodeCounts', output.facilityNodeCounts],
      ['output.facilityCostSums', output.facilityCostSums]
    ] as const) {
      if (view && view.length !== props.facilities.length) {
        throw new Error(`${id} ${name} length must equal facilities length`);
      }
    }
    for (const [name, view] of [
      ['facilityCount', typeof props.facilityCount === 'object' ? props.facilityCount : undefined],
      ['activeIterations', props.activeIterations],
      ['costLimit', props.costLimit],
      ['topology.status.complete', this.topologyComplete],
      ['output.status.inputIncomplete', output.status?.inputIncomplete],
      ['output.status.converged', output.status?.converged],
      ['output.status.iterationLimitReached', output.status?.iterationLimitReached]
    ] as const) {
      if (view) {
        validateRequirement(id, view.length === 1, `${name} must contain exactly one row`);
      }
    }
    for (const [name, view] of [
      ['output.costs', output.costs],
      ['output.predecessors', output.predecessors]
    ] as const) {
      if (view && view.length !== nodeCount) {
        throw new Error(`${id} ${name} length must equal the node count`);
      }
    }
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS
    );
    validateCapacity(
      id,
      'maximumLabelIterations',
      this.maximumLabelIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS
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
      'maximumTieIterations',
      this.maximumTieIterations,
      1,
      GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS
    );
    const outputs = [
      output.assignments,
      output.costs,
      output.predecessors,
      output.facilityNodeCounts,
      output.facilityCostSums,
      output.status?.inputIncomplete,
      output.status?.converged,
      output.status?.iterationLimitReached
    ]
      .filter(view => view !== undefined)
      .map(view =>
        view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer
      );
    const inputs = [
      ...getGPUNetworkTopologyViews(props.topology),
      this.topologyComplete,
      props.facilities,
      props.facilityCosts,
      typeof props.facilityCount === 'object' ? props.facilityCount : undefined,
      props.activeIterations,
      props.costLimit
    ]
      .filter(view => view !== undefined)
      .map(view =>
        view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer
      );
    validateRequirement(
      id,
      new Set(outputs).size === outputs.length && outputs.every(buffer => !inputs.includes(buffer)),
      'outputs must use separate buffers from each other and from inputs'
    );
  }

  /**
   * Returns the reachability nodes, then label initialize, seed, tight-edge, frontier seed and
   * `maximumLabelIterations` label round nodes, and optional finalize and per-facility aggregation nodes.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations, localIterations} = this;
    const {output} = props;
    const {offsets, neighbors, weights} = props.topology;
    const labelIterations = this.maximumLabelIterations;
    const nodeCount = output.assignments.length;
    const costLayout = getFrontierPhaseLayout(maximumIterations);
    const labelLayout = getFrontierPhaseLayout(labelIterations);
    const predecessorLayout = getFrontierPhaseLayout(this.maximumTieIterations);
    validateNetworkViewBindings(id, graph, getViews(props), {
      nodeColumns: nodeCount * 4,
      tieLevelsAndCosts: output.predecessors ? nodeCount * 8 : 4,
      tieLabelsAndWeights: output.predecessors ? (nodeCount + neighbors.length) * 4 : 4,
      frontierQueues: nodeCount * 8,
      costControl: costLayout.controlWordCount * 4,
      costDispatch: costLayout.dispatchSlotCount * FRONTIER_DISPATCH_SLOT_WORDS * 4,
      labelControl:
        (labelLayout.controlWordCount +
          (output.predecessors ? predecessorLayout.controlWordCount : 0)) *
        4,
      labelDispatch:
        (labelLayout.dispatchSlotCount +
          (output.predecessors ? predecessorLayout.dispatchSlotCount : 0)) *
        FRONTIER_DISPATCH_SLOT_WORDS *
        4,
      edgeBits: Math.max(1, Math.ceil(neighbors.length / 32)) * 4,
      reachabilityConverged: 4
    });
    const costs = output.costs ?? createTransientView(graph, `${id}-costs`, 'float32', nodeCount);
    const reachabilityConverged =
      output.status?.converged || output.status?.iterationLimitReached
        ? createTransientView(graph, `${id}-reachability-converged`, 'uint32', 1)
        : undefined;
    const inputIncomplete =
      output.status?.inputIncomplete ??
      (this.topologyComplete
        ? createTransientView(graph, `${id}-internal-input-incomplete`, 'uint32', 1)
        : undefined);
    const labels = output.assignments;
    const phase: FrontierPhase = {
      maximumIterations: labelIterations,
      stampBase: 0,
      controlWordOffset: 0,
      dispatchSlotOffset: 0
    };
    const layout = getFrontierPhaseLayout(labelIterations);
    // With predecessors, a level phase over same-label equal-cost edges follows the label phase in
    // the same frontier state (stamps continue above the label phase).
    const tieLayout = getFrontierPhaseLayout(this.maximumTieIterations);
    const tiePhase: FrontierPhase | undefined = output.predecessors
      ? {
          maximumIterations: this.maximumTieIterations,
          stampBase: getFrontierPhaseMaximumStamp(phase),
          controlWordOffset: layout.controlWordCount,
          dispatchSlotOffset: layout.dispatchSlotCount
        }
      : undefined;
    const state = createFrontierState(graph, `${id}-label`, {
      nodeCount,
      controlWordCount: layout.controlWordCount + (tiePhase ? tieLayout.controlWordCount : 0),
      dispatchSlotCount: layout.dispatchSlotCount + (tiePhase ? tieLayout.dispatchSlotCount : 0)
    });
    const tightBits = createTransientView(
      graph,
      `${id}-label-tight-bits`,
      'uint32',
      Math.max(1, Math.ceil(neighbors.length / 32))
    );
    const csr = {offsets, neighbors, weights};
    const nodes: GPUCommandNode<Parameters>[] = [
      ...new GPUNetworkReachability({
        id: `${id}-reachability`,
        topology: props.topology,
        startNodes: props.facilities,
        startCosts: props.facilityCosts,
        startCount: props.facilityCount,
        costLimit: props.costLimit,
        maximumIterations,
        // The resolved value (default 16), so the cost phase and the label phase chain the same
        // number of hops (review B-12).
        localIterations,
        activeIterations: props.activeIterations,
        output: {costs, status: {converged: reachabilityConverged, inputIncomplete}}
      }).getCommandNodes(graph),
      createServiceAreasLabelInitializeNode<Parameters>(graph, {
        id: `${id}-label-initialize`,
        nodeCount,
        maximumIterations: labelIterations,
        state,
        phase,
        labels,
        tightBits,
        activeIterations: props.activeIterations
      })
    ];
    if (props.facilities.length > 0) {
      nodes.push(
        createServiceAreasLabelSeedNode<Parameters>(graph, {
          id: `${id}-label-seed`,
          nodeCount,
          facilities: props.facilities,
          facilityCosts: props.facilityCosts,
          facilityCount: props.facilityCount,
          costs,
          labels
        })
      );
    }
    nodes.push(
      createServiceAreasTightEdgesNode<Parameters>(graph, {
        id: `${id}-label-tight-edges`,
        nodeCount,
        csr,
        costs,
        tightBits
      }),
      createServiceAreasLabelFrontierSeedNode<Parameters>(graph, {
        id: `${id}-label-frontier-seed`,
        nodeCount,
        state,
        phase,
        labels
      })
    );
    for (let round = 0; round < labelIterations; round++) {
      nodes.push(
        createServiceAreasLabelRoundNode<Parameters>(graph, {
          id: `${id}-label-round-${round}`,
          nodeCount,
          state,
          phase,
          round,
          localIterations,
          csr,
          tightBits,
          labels
        })
      );
    }
    if (output.predecessors && tiePhase) {
      nodes.push(
        ...this.getPredecessorNodes(graph, {
          state,
          tiePhase,
          costs,
          predecessors: output.predecessors
        })
      );
    }
    if (reachabilityConverged) {
      nodes.push(
        createServiceAreasFinalizeNode<Parameters>(graph, {
          id: `${id}-finalize`,
          state,
          phase,
          tiePhase,
          reachabilityConverged,
          converged: output.status?.converged,
          iterationLimitReached: output.status?.iterationLimitReached
        })
      );
    }
    // GPUGroupAggregation skips out-of-range keys (NONE) and non-finite values, so unassigned
    // rows with +Infinity costs never contribute and no mask is needed.
    if (output.facilityNodeCounts && props.facilities.length > 0) {
      nodes.push(
        ...new GPUGroupAggregation({
          id: `${id}-facility-node-counts`,
          keys: output.assignments,
          output: output.facilityNodeCounts
        }).getCommandNodes(graph)
      );
    }
    if (output.facilityCostSums && props.facilities.length > 0) {
      const {maxBufferSize, maxStorageBufferBindingSize} = graph.device.limits;
      nodes.push(
        ...new GPUGroupAggregation({
          id: `${id}-facility-cost-sums`,
          keys: output.assignments,
          values: costs,
          output: output.facilityCostSums,
          operation: 'sum',
          maxReductionScratchBytes: Math.min(maxBufferSize, maxStorageBufferBindingSize)
        }).getCommandNodes(graph)
      );
    }
    return nodes;
  }

  /**
   * Predecessors inside each service area: the `GPUNetworkReachability` predecessor and tie-level
   * passes with every tight edge restricted to endpoints of the same label, and roots restricted
   * to facility nodes labelled with their own facility row.
   */
  private getPredecessorNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    context: {
      state: ReturnType<typeof createFrontierState>;
      tiePhase: FrontierPhase;
      costs: GraphDataView<'float32'>;
      predecessors: GraphDataView<'uint32'>;
    }
  ): GPUCommandNode<Parameters>[] {
    const {id, props, localIterations} = this;
    const {state, tiePhase, costs, predecessors} = context;
    const {offsets, neighbors, weights} = props.topology;
    const nodeCount = props.output.assignments.length;
    const labels = props.output.assignments;
    const csr = {offsets, neighbors, weights};
    const levels = createTransientView(graph, `${id}-tie-levels`, 'uint32', 2 * nodeCount);
    const tie = {
      levels,
      costs,
      weights,
      labeledWeights: {
        labels,
        packed: createTransientView(
          graph,
          `${id}-tie-labels-and-weights`,
          'uint32',
          nodeCount + neighbors.length
        )
      }
    };
    const nodes: GPUCommandNode<Parameters>[] = [
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-predecessors`,
        operation: 'GPUNetworkServiceAreas',
        view: predecessors,
        type: 'u32',
        value: '0xffffffffu'
      }),
      createReachabilityTieInitializeNode<Parameters>(graph, {
        id: `${id}-tie-initialize`,
        state,
        tiePhase,
        tie
      }),
      createReachabilityPredecessorsNode<Parameters>(graph, {
        id: `${id}-predecessors`,
        nodeCount,
        csr,
        costs,
        predecessors,
        levels,
        labels
      })
    ];
    if (props.facilities.length > 0) {
      nodes.push(
        createReachabilityTieRootsNode<Parameters>(graph, {
          id: `${id}-tie-roots`,
          nodeCount,
          state,
          phase: tiePhase,
          sources: props.facilities,
          sourceCosts: props.facilityCosts,
          sourceCount: props.facilityCount,
          // A facility above the cost limit never equals its node's limited cost.
          hasCostLimit: false,
          costs,
          levels,
          labels
        })
      );
    }
    nodes.push(
      createReachabilityTieSeedNode<Parameters>(graph, {
        id: `${id}-tie-seed`,
        state,
        tiePhase,
        offsets,
        neighbors,
        tie
      })
    );
    for (let round = 0; round < this.maximumTieIterations; round++) {
      nodes.push(
        createReachabilityTieLevelNode<Parameters>(graph, {
          id: `${id}-tie-level-${round}`,
          state,
          tiePhase,
          round,
          localIterations,
          offsets,
          neighbors,
          tie
        })
      );
    }
    nodes.push(
      createReachabilityTiePredecessorsNode<Parameters>(graph, {
        id: `${id}-tie-predecessors`,
        offsets,
        neighbors,
        tie,
        predecessors
      })
    );
    return nodes;
  }
}

/** Retains graph-view identities while capturing the layout and certificate once. */
function snapshotServiceAreasProps(
  props: GPUNetworkServiceAreasProps
): GPUNetworkServiceAreasProps {
  const captured = captureConstructionFields(props, [
    'id',
    'topology',
    'facilities',
    'facilityCosts',
    'facilityCount',
    'costLimit',
    'maximumIterations',
    'maximumLabelIterations',
    'localIterations',
    'activeIterations',
    'maximumTieIterations',
    'output'
  ]);
  const topology =
    captured.topology &&
    captureConstructionFields(captured.topology, [
      'offsets',
      'neighbors',
      'weights',
      'nodePositions',
      'status'
    ]);
  const topologyStatus = topology?.status;
  const output = captureConstructionFields(captured.output, [
    'assignments',
    'costs',
    'predecessors',
    'facilityNodeCounts',
    'facilityCostSums',
    'status'
  ]);
  return Object.freeze({
    ...captured,
    topology:
      topology &&
      Object.freeze({
        ...topology,
        status:
          topologyStatus && typeof topologyStatus === 'object'
            ? captureConstructionFields(topologyStatus, ['complete'])
            : topologyStatus
      }),
    output: Object.freeze({
      ...output,
      status:
        output.status &&
        captureConstructionFields(output.status, [
          'inputIncomplete',
          'converged',
          'iterationLimitReached'
        ])
    })
  });
}

/** Returns every view referenced by the props. */
function getViews(props: GPUNetworkServiceAreasProps): (GraphDataView | undefined)[] {
  const {output} = props;
  return [
    ...getGPUNetworkTopologyViews(props.topology),
    props.topology.status?.complete,
    props.facilities,
    props.facilityCosts,
    typeof props.facilityCount === 'object' ? props.facilityCount : undefined,
    props.costLimit,
    props.activeIterations,
    output.assignments,
    output.costs,
    output.predecessors,
    output.facilityNodeCounts,
    output.facilityCostSums,
    output.status?.inputIncomplete,
    output.status?.converged,
    output.status?.iterationLimitReached
  ];
}
