// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createNetworkTimeRoutingElapsedNode,
  preflightNetworkTimeRouting
} from './network-time-routing-elapsed';
import {
  validateNetworkOptimizationBindings,
  validateNetworkOptimizationInputOutputBuffers
} from './network-optimization-bindings';

import {createTransientView} from '@luma.gl/graph/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  createNetworkOptimizationStatusNodes,
  getNetworkOptimizationStatusViews,
  validateNetworkOptimizationStatus
} from './network-optimization-status';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateGPUStorageBindingByteLength,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUNetworkEdgeEndpoints} from './prepare-flow-demands';

import {
  MAXIMUM_STATE_COUNT,
  MAXIMUM_TRANSITION_COUNT,
  MAXIMUM_SAMPLES_PER_TRANSITION,
  MAXIMUM_RELAXATIONS,
  getNetworkTimeRoutingCostRowsPerTransition,
  getNetworkTimeRoutingScheduleCostRequirement,
  snapshotNetworkTimeRoutingSchedule,
  validateNetworkTimeRoutingBudget,
  validateNetworkTimeRoutingOptions,
  type NetworkTimeRoutingSchedule
} from './network-time-routing-parameters';

/** Rows of the `endpoints` view: initial state and physical destination vertex. */
const ENDPOINT_COUNT = 2;
/** Words of the `summary` view: valid, converged, target state, arrival time bits. */
const SUMMARY_WORD_COUNT = 4;
const ROUTING_STATUS_FIELDS = [
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

export type GPUNetworkTimeRoutingOutput = {
  arrivals: GraphDataView<'float32'>;
  /** Optional duration per state. Scheduled routes subtract departure from the arrival label. */
  elapsedTimes?: GraphDataView<'float32'>;
  /** Transition index per state; 0xffffffff for initial/unreached. */
  predecessorTransitions: GraphDataView<'uint32'>;
  /** [valid, converged, targetState, arrivalTimeBits]. */
  summary: GraphDataView<'uint32'>;
  /** invalidCount is 1 for rejected inputs or nonfinite arrival arithmetic.
   * iterationCount counts executed transition sweeps, including the final no-change sweep.
   * Invalid problems set neither converged nor iterationLimitReached.
   */
  status?: GPUInvalidStatusPort & GPUIterationStatusPort;
};

export type GPUNetworkTimeRoutingProps = {
  id?: string;
  /** Physical vertex of each explicit routing/restriction state. */
  stateVertices: GraphDataView<'uint32'>;
  /** Directed transitions between expanded states. */
  transitions: GraphDataView<'uint32x2'>;
  /** Affine duration, or fixed-width [departure,arrival] samples for each transition. */
  costModel?: 'affine-duration' | 'piecewise-arrival';
  /** At least two samples per transition in piecewise mode. Times/arrivals must be nondecreasing. */
  samplesPerTransition?: number;
  /** Piecewise mode waits until the first sample; after the last, its duration is held constant. */
  waitingPolicy?: 'wait-until-first-sample';
  /** Opt into waiting for closed departure windows or discrete timetable legs. */
  schedule?: NetworkTimeRoutingSchedule;
  /**
   * [base duration, slope] per transition, or transition-major [departure, arrival] pairs.
   * A window uses two rows (opening and closing) and a timetable leg uses one row.
   */
  costs: GraphDataView<'float32x2'>;
  /** [initial state, physical destination vertex]. */
  endpoints: GraphDataView<'uint32'>;
  /**
   * Nonnegative clock time in the duration unit. Rebase t′ = t - origin together with costs:
   * affine base′ = base + slope * origin (base in duration units, slope duration/time).
   * Departure 100 and [10, .5] become 0 and [60, .5], preserving duration 60.
   * For piecewise schedules subtract origin from both time columns; all relative samples
   * must remain nonnegative and retain the ordered FIFO constraints.
   */
  departure: GraphDataView<'float32'>;
  maximumRelaxations?: number;
  output: GPUNetworkTimeRoutingOutput;
};

/** Allocation-free validation shared by direct routing and departure-window wrappers. */
export function validateNetworkTimeRoutingInputs(
  id: string,
  props: Pick<
    GPUNetworkTimeRoutingProps,
    | 'stateVertices'
    | 'transitions'
    | 'costs'
    | 'costModel'
    | 'samplesPerTransition'
    | 'waitingPolicy'
    | 'schedule'
    | 'maximumRelaxations'
  >
): void {
  validateNetworkTimeRoutingOptions(id, props);
  validateSinglePackedView(props.stateVertices, ['uint32'], `${id} stateVertices`, id);
  validateSinglePackedView(props.transitions, ['uint32x2'], `${id} transitions`, id);
  validateSinglePackedView(props.costs, ['float32x2'], `${id} costs`, id);
  validateCapacity(id, 'stateVertices rows', props.stateVertices.length, 1, MAXIMUM_STATE_COUNT);
  validateCapacity(id, 'transitions rows', props.transitions.length, 0, MAXIMUM_TRANSITION_COUNT);
  if (props.costModel === 'piecewise-arrival') {
    validateCapacity(
      id,
      'samplesPerTransition',
      props.samplesPerTransition as number,
      2,
      MAXIMUM_SAMPLES_PER_TRANSITION
    );
  }
  validateNetworkTimeRoutingBudget(id, props, props.stateVertices.length, MAXIMUM_RELAXATIONS);
  const costRowsPerTransition = getNetworkTimeRoutingCostRowsPerTransition(props);
  validateRequirement(
    id,
    props.costs.length === props.transitions.length * costRowsPerTransition,
    props.schedule
      ? getNetworkTimeRoutingScheduleCostRequirement(props.schedule.kind)
      : 'costs must hold samplesPerTransition rows per transition (one for the affine model)'
  );
}

/**
 * Earliest-arrival routing on caller-prepared restriction states. Affine and piecewise modes
 * retain FIFO semantics. Scheduled modes allow waiting at every state, with one time window or
 * timetable leg per transition. Use parallel transitions for multiple windows or departures.
 * A valid, converged result certifies reachability at the working clock precision.
 * Exhausted labels are incumbents.
 *
 * Reference tier (contributor contract rule 2): one cooperative workgroup commits transitions
 * in scan order, with a barrier after each transition, O(rounds * transitions) barriers,
 * with at most 256 states, 4,096 transitions and 65,536 relaxation rounds (default: one per
 * state), enforced at construction. FIFO labels store elapsed durations. Scheduled labels store
 * arrivals on the declared clock, so boarding compares directly with the supplied departure times.
 * Interpolated window arrivals round to float32 before boarding. A mathematically late arrival
 * can board if it rounds to the connecting departure.
 * Compile-time: view lengths, costModel, samplesPerTransition, waitingPolicy, maximumRelaxations,
 * schedule and optional output views. Per-frame: state vertices, transitions, costs, endpoints and departure.
 * Every encoding rewrites the outputs.
 */
export class GPUNetworkTimeRouting implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUNetworkTimeRoutingProps;
  constructor(inputProps: GPUNetworkTimeRoutingProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'stateVertices',
      'transitions',
      'costModel',
      'samplesPerTransition',
      'waitingPolicy',
      'schedule',
      'costs',
      'endpoints',
      'departure',
      'maximumRelaxations',
      'output'
    ]);
    this.id = fields.id ?? 'network-time-routing';
    const {id} = this;
    validateRequirement(
      id,
      !!fields.output && typeof fields.output === 'object',
      'output must provide arrivals, predecessorTransitions and summary'
    );
    const output = captureConstructionFields(fields.output, [
      'arrivals',
      'elapsedTimes',
      'predecessorTransitions',
      'summary',
      'status'
    ]);
    if (output.status) {
      for (const name of Object.keys(output.status)) {
        validateRequirement(
          id,
          ROUTING_STATUS_FIELDS.some(field => field === name),
          `output.status.${name} must be a supported field (${ROUTING_STATUS_FIELDS.join(', ')})`
        );
      }
    }
    const props = Object.freeze({
      ...fields,
      schedule:
        fields.schedule === undefined
          ? undefined
          : snapshotNetworkTimeRoutingSchedule(id, fields.schedule),
      output: Object.freeze({
        ...output,
        status:
          output.status && captureWritableStatusFields(id, output.status, ROUTING_STATUS_FIELDS)
      })
    });
    this.props = props;
    validateNetworkTimeRoutingInputs(id, props);
    validateSinglePackedView(props.endpoints, ['uint32'], `${id} endpoints`, id);
    validateSinglePackedView(
      props.output.predecessorTransitions,
      ['uint32'],
      `${id} output.predecessorTransitions`,
      id
    );
    validateSinglePackedView(props.output.summary, ['uint32'], `${id} output.summary`, id);
    validateSinglePackedView(props.departure, ['float32'], `${id} departure`, id);
    validateSinglePackedView(props.output.arrivals, ['float32'], `${id} output.arrivals`, id);
    validateRequirement(
      id,
      props.endpoints.length === ENDPOINT_COUNT,
      `endpoints must hold ${ENDPOINT_COUNT} rows: initial state and destination vertex`
    );
    validateRequirement(id, props.departure.length === 1, 'departure must hold one row');
    validateRequirement(
      id,
      props.output.arrivals.length === props.stateVertices.length,
      'output.arrivals must hold one row per state'
    );
    validateRequirement(
      id,
      props.output.predecessorTransitions.length === props.stateVertices.length,
      'output.predecessorTransitions must hold one row per state'
    );
    validateRequirement(
      id,
      props.output.summary.length === SUMMARY_WORD_COUNT,
      `output.summary must hold ${SUMMARY_WORD_COUNT} rows`
    );
    if (props.output.elapsedTimes) {
      validateSinglePackedView(
        props.output.elapsedTimes,
        ['float32'],
        `${id} output.elapsedTimes`,
        id
      );
      validateRequirement(
        id,
        props.output.elapsedTimes.length === props.stateVertices.length,
        'output.elapsedTimes must have one row per state'
      );
    }
    validateNetworkOptimizationStatus(
      id,
      [
        props.output.arrivals,
        ...(props.output.elapsedTimes ? [props.output.elapsedTimes] : []),
        props.output.predecessorTransitions,
        props.output.summary
      ],
      props.output.status
    );
    validateNetworkOptimizationInputOutputBuffers(
      this.id,
      getTimeRoutingOutputViews(props.output),
      [props.stateVertices, props.transitions, props.costs, props.endpoints, props.departure]
    );
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateNetworkOptimizationBindings(
      graph,
      id,
      Object.fromEntries(
        [
          props.stateVertices,
          props.transitions,
          props.costs,
          props.endpoints,
          props.departure,
          ...getTimeRoutingOutputViews(props.output)
        ].map((view, index) => [`view ${index}`, view])
      )
    );

    // A fifth private summary word tracks sweeps only when requested. The solve already uses
    // eight bindings; publish its four public words separately rather than adding a ninth binding.
    const countsIterations = Boolean(props.output.status?.iterationCount);
    if (countsIterations) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'summary with iteration count',
        (SUMMARY_WORD_COUNT + 1) * 4,
        'omit output.status.iterationCount or request a larger binding limit'
      );
    }
    preflightNetworkTimeRouting(graph, id, props);
    const summary = countsIterations
      ? createTransientView(
          graph,
          `${id}-summary-with-iterations`,
          'uint32',
          SUMMARY_WORD_COUNT + 1
        )
      : props.output.summary;
    const labels = props.schedule
      ? props.output.arrivals
      : (props.output.elapsedTimes ??
        createTransientView(graph, `${id}-elapsed-times`, 'float32', props.stateVertices.length));
    const nodes = [
      createNetworkTimeRoutingElapsedNode(
        graph,
        id,
        props,
        props.output.predecessorTransitions,
        labels,
        summary,
        countsIterations
      )
    ];
    if (countsIterations) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-summary`,
          operation: 'GPUNetworkTimeRouting',
          variant: 'publish-summary',
          invocationCount: SUMMARY_WORD_COUNT,
          bindings: [
            {name: 'source', view: summary, type: 'u32', access: 'read'},
            {name: 'destination', view: props.output.summary, type: 'u32', access: 'read_write'}
          ],
          body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
        })
      );
    }
    nodes.push(
      ...createNetworkOptimizationStatusNodes(
        graph,
        id,
        'GPUNetworkTimeRouting',
        summary,
        props.output.status,
        {
          invalidCount: '1u - summary[summaryOffset]',
          iterationCount: 'summary[summaryOffset + 4u]',
          converged: 'summary[summaryOffset] * summary[summaryOffset + 1u]',
          iterationLimitReached: 'summary[summaryOffset] * (1u - summary[summaryOffset + 1u])'
        }
      )
    );
    const sourceName = props.schedule ? 'arrivals' : 'elapsed';
    const destinationName = props.schedule ? 'elapsed' : 'arrivals';
    const publishedTimes = props.schedule ? props.output.elapsedTimes : props.output.arrivals;
    if (publishedTimes) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-publish-${destinationName}`,
          operation: 'GPUNetworkTimeRouting',
          variant: props.schedule ? 'scheduled-elapsed' : 'absolute-arrivals',
          invocationCount: props.stateVertices.length,
          bindings: [
            {name: sourceName, view: labels, type: 'f32', access: 'read'},
            {name: 'departure', view: props.departure, type: 'f32', access: 'read'},
            {name: destinationName, view: publishedTimes, type: 'f32', access: 'read_write'}
          ],
          body: props.schedule
            ? `let arrivalTime = arrivals[arrivalsOffset + index];
if ((bitcast<u32>(arrivalTime) & 0x7f800000u) == 0x7f800000u) {
  elapsed[elapsedOffset + index] = arrivalTime;
} else {
  elapsed[elapsedOffset + index] = max(0.0, arrivalTime - departure[departureOffset]);
}`
            : `let duration = elapsed[elapsedOffset + index];
var missingBits = 0x7f800000u;
arrivals[arrivalsOffset + index] = select(bitcast<f32>(missingBits), departure[departureOffset] + duration, (bitcast<u32>(duration) & 0x7f800000u) != 0x7f800000u);`
        })
      );
    }
    return nodes;
  }
}

function getTimeRoutingOutputViews(output: GPUNetworkTimeRoutingProps['output']): GraphDataView[] {
  return [
    output.arrivals,
    ...(output.elapsedTimes ? [output.elapsedTimes] : []),
    output.predecessorTransitions,
    output.summary,
    ...getNetworkOptimizationStatusViews(output.status)
  ];
}

/**
 * Prepares reachable routing states on the CPU using the proper-prefix automaton of forbidden
 * edge sequences. Parallel edges retain distinct identities. The expanded graph can contain up
 * to 256 states and 4,096 transitions.
 *
 * @returns Packed Uint32Array columns with their GPU `formats` and row counts:
 * - `stateVertices`: `uint32`, `stateCount` rows, one physical vertex per expanded state.
 * - `transitions`: `uint32x2`, `transitionCount` rows, one interleaved pair of expanded-state
 *   endpoints per allowed transition (two array elements per row).
 * - `originalEdges`: `uint32`, `transitionCount` rows, one original edge index per transition
 *   for mapping costs and predecessors.
 * - `initialStates`: `uint32`, `nodeCount` rows, one empty-history state index per physical vertex.
 */
export function prepareGPUNetworkRestrictionStates(props: {
  nodeCount: number;
  /** Directed [source, target] vertex pairs, indexed by original edge ID. */
  edges: readonly GPUNetworkEdgeEndpoints[];
  /** Forbidden sequences of original edge indices. */
  restrictions: readonly (readonly number[])[];
}) {
  const id = 'prepareGPUNetworkRestrictionStates';
  validateRequirement(
    id,
    typeof props === 'object' && props !== null && !Array.isArray(props),
    `options must be passed as {nodeCount, edges, restrictions}; received ${typeof props === 'number' ? props : typeof props}`
  );
  const {nodeCount, edges, restrictions} = props;
  validateCapacity(id, 'nodeCount', nodeCount, 1, MAXIMUM_STATE_COUNT);
  for (const [edgeIndex, edge] of edges.entries()) {
    validateRequirement(
      id,
      Array.isArray(edge) && edge.length === 2,
      `edges[${edgeIndex}] must be the tuple [source, target]; received ${Array.isArray(edge) ? `length ${edge.length}` : typeof edge}`
    );
    const [source, target] = edge;
    validateRequirement(
      id,
      Number.isInteger(source) &&
        Number.isInteger(target) &&
        source >= 0 &&
        source < nodeCount &&
        target >= 0 &&
        target < nodeCount,
      `edges[${edgeIndex}] source and target must be integers in [0, ${nodeCount - 1}]; received [${source}, ${target}]`
    );
  }
  const prefixes: number[][] = [[]];
  const keys = new Set(['']);
  for (const restriction of restrictions) {
    validateRequirement(
      id,
      restriction.length > 0 &&
        restriction.every(edge => Number.isInteger(edge) && edge >= 0 && edge < edges.length),
      'each restriction must list at least one edge index below the edge count'
    );
    for (let length = 1; length < restriction.length; length++) {
      const prefix = restriction.slice(0, length);
      const key = prefix.join(',');
      if (!keys.has(key)) {
        keys.add(key);
        prefixes.push(prefix);
      }
    }
  }
  // Keep only reachable automaton/vertex pairs, while retaining one empty-history source per vertex.
  const stateVertices: number[] = Array.from({length: nodeCount}, (_, vertex) => vertex);
  const statePrefixes: number[] = Array.from({length: nodeCount}, () => 0);
  const states = new Map(stateVertices.map(vertex => [`0:${vertex}`, vertex]));
  const transitions: number[] = [];
  const originalEdges: number[] = [];
  const endsWith = (sequence: readonly number[], suffix: readonly number[]) =>
    sequence.length >= suffix.length &&
    suffix.every((value, offset) => sequence[sequence.length - suffix.length + offset] === value);
  for (let state = 0; state < stateVertices.length; state++) {
    const prefix = prefixes[statePrefixes[state]];
    edges.forEach(([source, target], originalEdge) => {
      if (source !== stateVertices[state]) return;
      const sequence = [...prefix, originalEdge];
      if (restrictions.some(restriction => endsWith(sequence, restriction))) return;
      let nextPrefix = 0;
      prefixes.forEach((candidate, candidateIndex) => {
        if (candidate.length > prefixes[nextPrefix].length && endsWith(sequence, candidate))
          nextPrefix = candidateIndex;
      });
      const key = `${nextPrefix}:${target}`;
      let destination = states.get(key);
      if (destination === undefined) {
        destination = stateVertices.length;
        validateMaximumCount(id, 'restriction states', destination + 1, MAXIMUM_STATE_COUNT);
        states.set(key, destination);
        stateVertices.push(target);
        statePrefixes.push(nextPrefix);
      }
      transitions.push(state, destination);
      originalEdges.push(originalEdge);
      validateMaximumCount(
        id,
        'restriction transitions',
        originalEdges.length,
        MAXIMUM_TRANSITION_COUNT
      );
    });
  }
  return {
    nodeCount,
    stateCount: stateVertices.length,
    transitionCount: originalEdges.length,
    formats: {
      stateVertices: 'uint32',
      transitions: 'uint32x2',
      originalEdges: 'uint32',
      initialStates: 'uint32'
    } as const,
    stateVertices: Uint32Array.from(stateVertices),
    transitions: Uint32Array.from(transitions),
    originalEdges: Uint32Array.from(originalEdges),
    initialStates: Uint32Array.from({length: nodeCount}, (_, vertex) => vertex)
  };
}
