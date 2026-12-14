// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateNetworkViewBindings,
  validateNetworkWritableViews,
  alignElementCount,
  NETWORK_ALIGNMENT_ELEMENTS
} from '../network-view-utils';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateSinglePackedView,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateNetworkTimeRoutingInputs,
  type GPUNetworkTimeRoutingProps
} from '../network-optimization/gpu-network-time-routing';
import {createNetworkTimeRoutingElapsedNode} from '../network-optimization/network-time-routing-elapsed';
import {snapshotNetworkTimeRoutingSchedule} from '../network-optimization/network-time-routing-parameters';
import {validateNetworkOptimizationBindings} from '../network-optimization/network-optimization-bindings';
import {getNetworkTravelTimePercentileRank} from './network-travel-time-percentile-rank';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {SCHEDULED_DEPARTURE_WINDOW_WGSL} from './scheduled-departure-window-wgsl';

const OPERATION = 'GPUNetworkTravelTimePercentiles';
// The cooperative router needs the most bindings of any stage in this batch.
const ROUTING_STORAGE_BINDING_COUNT = 8;
const ROUTING_WORKGROUP_SIZE = 64;

/** Most departure times of the window: the per-vertex sort is a private array of this size. */
export const GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_DEPARTURE_COUNT = 60;
/** Most percentiles: one output column each, and the percentile list is compiled into the shader. */
export const GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_PERCENTILE_COUNT = 16;
/** Rows of `window`: first departure and step between departures. */
const WINDOW_LENGTH = 2;
/** Words per routing summary (valid, converged, target state, arrival bits). */
const ROUTING_SUMMARY_LENGTH = 4;

/**
 * Properties for {@link GPUNetworkTravelTimePercentiles}.
 *
 * Compile-time: view shapes, `departureCount`, `percentiles`, `vertexCount`, model and budget options.
 * Per-frame: `stateVertices`, `transitions`, `costs`, `window` and `initialState` contents.
 */
export type GPUNetworkTravelTimePercentilesProps = Pick<
  GPUNetworkTimeRoutingProps,
  'stateVertices' | 'transitions' | 'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'costs'
> & {
  /** Prefix for generated node and transient IDs. Defaults to `'network-travel-time-percentiles'`. */
  id?: string;
  /** Number of physical vertices; every `stateVertices` entry is below it. */
  vertexCount: number;
  /** One row: the initial state (the origin's empty-history state). */
  initialState: GraphDataView<'uint32'>;
  /** Departures in the window, 1 to 60: `window[0] + k * window[1]` for `k < departureCount`. */
  departureCount: number;
  /**
   * Percentiles in `(0, 100]`, ascending, at most 16. The `p`-th percentile of `n` departures is
   * the value of 1-based rank `ceil(p / 100 * n)` of the ascending travel times (nearest rank),
   * departures that cannot reach a vertex counting as `+Infinity`. The rank is exact for the
   * percentile's shortest decimal (`String(p)`), so a typed decimal such as `99.9` behaves as
   * written rather than as the binary64 just above it.
   */
  percentiles: readonly number[];
  /**
   * Two rows: the first relative departure and the step between departures. A negative step
   * produces a descending window. Each generated departure is valid only if finite and nonnegative
   * and its routing inputs are valid, so one window can mix valid and invalid departures.
   * Rebase t′ = t - origin together with affine base′ = base + slope * origin.
   * For piecewise and scheduled costs subtract origin from both time columns, retaining nonnegative
   * times. With `schedule`, the first departure uses its clock and the step uses its time unit.
   * Both the index-times-step product and the subsequent sum round to nearest-even float32.
   */
  window: GraphDataView<'float32'>;
  /** Prepared windows or timetable legs. Use `schedule.maximumIterations` for the sweep budget. */
  schedule?: GPUNetworkTimeRoutingProps['schedule'];
  /** Forwarded to `GPUNetworkTimeRouting.props.maximumRelaxations`. */
  maximumRelaxations?: number;
  output: {
    /**
     * `vertexCount * percentiles.length` rows, vertex-major: travel time (arrival minus departure,
     * minimum over the vertex's states) at each percentile; `+Infinity` when too few departures
     * reach the vertex. If status is omitted, any invalid or unconverged departure suppresses
     * every travel-time row with NaN instead of publishing uncertified incumbents.
     */
    travelTimes: GraphDataView<'float32'>;
    /** Optional `vertexCount` rows: how many departures reach each vertex; zero when suppressed. */
    reachedCounts?: GraphDataView<'uint32'>;
    /**
     * Optional `departureCount * 2` rows: per departure `[valid, converged]` from its routing run.
     * A run that is not valid or not converged makes the percentiles unreliable. Requesting
     * this certificate retains incumbent travelTimes and reachedCounts for inspection.
     */
    status?: GraphDataView<'uint32'>;
  };
};

/**
 * Travel-time percentiles over a departure window on a time-dependent or scheduled network: the
 * departure-time analogue of r5r's `time_window` (one result per departure, then percentiles of
 * the travel time at each destination).
 *
 * The window is an unrolled GPU batch: one routing solve per departure, each over the same
 * restriction automaton. FIFO models use the minimum elapsed label over a vertex's states
 * directly. With `schedule`, boarding uses the router's stored float32 arrival labels. The
 * percentile kernel takes the earliest accepted label at each vertex, subtracts that departure
 * and clamps to zero, preserving unreachable infinity. One thread per vertex sorts its at most
 * 60 elapsed values. Routing labels and summaries stay on the GPU.
 *
 * Reference tier (contributor contract rule 2): each departure uses one cooperative 64-lane
 * workgroup, committing transitions in input order with a barrier per transition (at most
 * 256 states and 4096 transitions per departure). A window declares `2 + departureCount` nodes,
 * including preparation and percentile publication. Each departure allows at most 65,536
 * relaxation rounds (default: the state count), and piecewise models allow at most 256 samples
 * per transition. These routing limits are checked before any transient is declared. The window
 * is regular; a list of arbitrary departures is not supported.
 */
export class GPUNetworkTravelTimePercentiles implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<ReturnType<typeof snapshotNetworkTravelTimePercentilesProps>>;
  /** One window node, one solve per departure, and percentiles. */
  readonly estimatedCommandNodeCount: number;

  constructor(originalProps: GPUNetworkTravelTimePercentilesProps) {
    const props = snapshotNetworkTravelTimePercentilesProps(originalProps);
    this.id = props.id ?? 'network-travel-time-percentiles';
    this.props = props;
    validateNetworkWritableViews(this.id, props.output);
    const {id} = this;
    validateNetworkTimeRoutingInputs(id, props);
    this.estimatedCommandNodeCount = 2 + props.departureCount;
    // Keep the historical budget diagnostic for invalid, oversized departure counts.
    // Every valid departure count fits both the old bound and the elapsed-only schedule.
    validateCommandNodeBudget(id, 2 + 2 * props.departureCount);
    validateCapacity(
      id,
      'departureCount',
      props.departureCount,
      1,
      GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_DEPARTURE_COUNT
    );
    validateCapacity(
      id,
      'percentiles rows',
      props.percentiles.length,
      1,
      GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_PERCENTILE_COUNT
    );
    validateCapacity(id, 'vertexCount', props.vertexCount);
    validateRequirement(
      id,
      props.percentiles.every(
        (percentile, index) =>
          Number.isFinite(percentile) &&
          percentile > 0 &&
          percentile <= 100 &&
          (index === 0 || percentile >= props.percentiles[index - 1])
      ),
      'percentiles must be ascending numbers in (0, 100]'
    );
    validateSinglePackedView(props.window, ['float32'], `${id} window`);
    validateSinglePackedView(props.initialState, ['uint32'], `${id} initialState`);
    validateSinglePackedView(props.output.travelTimes, ['float32'], `${id} output.travelTimes`);
    validateViewLength(id, 'window', props.window, WINDOW_LENGTH);
    validateViewLength(id, 'initialState', props.initialState, 1);
    validateViewLength(
      id,
      'output.travelTimes',
      props.output.travelTimes,
      props.vertexCount * props.percentiles.length
    );
    if (props.output.reachedCounts) {
      validateSinglePackedView(
        props.output.reachedCounts,
        ['uint32'],
        `${id} output.reachedCounts`
      );
      validateViewLength(id, 'output.reachedCounts', props.output.reachedCounts, props.vertexCount);
    }
    if (props.output.status) {
      validateSinglePackedView(props.output.status, ['uint32'], `${id} output.status`);
      validateViewLength(id, 'output.status', props.output.status, 2 * props.departureCount);
    }
    validateGraphOutputsDisjointFromInputs(id, Object.values(props.output), [
      props.stateVertices,
      props.transitions,
      props.costs,
      props.initialState,
      props.window
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output, departureCount} = props;
    const firstRoutingId = `${id}-routing-0`;
    validateNetworkViewBindings(id, graph, [
      props.stateVertices,
      props.transitions,
      props.costs,
      props.initialState,
      props.window,
      ...Object.values(output)
    ]);
    // Check physical buffer usage once, before registering any of the batch's scratch IDs.
    validateNetworkOptimizationBindings(graph, firstRoutingId, {
      'view 0': props.stateVertices,
      'view 1': props.transitions,
      'view 2': props.costs
    });
    validateNetworkOptimizationBindings(graph, id, {
      window: props.window,
      initialState: props.initialState,
      ...output
    });
    const {maxStorageBuffersPerShaderStage, maxBufferSize} = graph.device.limits;
    if (maxStorageBuffersPerShaderStage < ROUTING_STORAGE_BINDING_COUNT) {
      throw new Error(
        `GPUNetworkTimeRouting: kernel ${firstRoutingId} binds ${ROUTING_STORAGE_BINDING_COUNT} storage buffers, ` +
          `more than the device limit of ${maxStorageBuffersPerShaderStage}`
      );
    }
    // Caller bindings and scratch sizes are checked separately. Preflight the dispatches here
    // so a device refusal cannot leave partially registered resources on the caller's graph.
    preflightWGSLKernelNode(graph, {
      id: firstRoutingId,
      operation: 'GPUNetworkTimeRouting',
      invocationCount: ROUTING_WORKGROUP_SIZE,
      workgroupSize: ROUTING_WORKGROUP_SIZE,
      bindings: []
    });
    const windowInvocationCount = Math.max(departureCount, 2);
    preflightWGSLKernelNode(graph, {
      id: `${id}-window`,
      operation: OPERATION,
      invocationCount: windowInvocationCount,
      bindings: []
    });
    preflightWGSLKernelNode(graph, {
      id: `${id}-percentiles`,
      operation: OPERATION,
      invocationCount: props.vertexCount,
      bindings: []
    });
    const stateCount = props.stateVertices.length;
    // Each solve binds the same view lengths and alignment residue. Padding is scratch only;
    // departure indices never reach WGSL text or pipeline constants.
    const stateStride = alignElementCount(stateCount);
    const parameterStride = NETWORK_ALIGNMENT_ELEMENTS;
    const scratchByteLengths = {
      departures: departureCount * parameterStride * 4,
      arrivals: departureCount * stateStride * 4,
      predecessors: stateCount * 4,
      summaries: departureCount * parameterStride * 4,
      endpoints: 8
    };
    validateNetworkViewBindings(id, graph, [], scratchByteLengths);
    for (const [name, byteLength] of Object.entries(scratchByteLengths)) {
      validateMaximumCount(id, `${name} byteLength`, byteLength, maxBufferSize, 'maxBufferSize');
    }
    const departures = createTransientView(
      graph,
      `${id}-departures`,
      'float32',
      departureCount * parameterStride
    );
    const arrivals = createTransientView(
      graph,
      `${id}-arrivals`,
      'float32',
      departureCount * stateStride
    );
    const predecessors = createTransientView(graph, `${id}-predecessors`, 'uint32', stateCount);
    const summaries = createTransientView(
      graph,
      `${id}-summaries`,
      'uint32',
      departureCount * parameterStride
    );
    const endpoints = createTransientView(graph, `${id}-endpoints`, 'uint32', 2);
    const slice = <Format extends 'float32' | 'uint32'>(
      view: GraphDataView<Format>,
      start: number,
      length: number
    ): GraphDataView<Format> =>
      graph.createDataView(view.buffer, {
        format: view.format,
        length,
        byteOffset: view.byteOffset + start * view.byteStride,
        byteStride: view.byteStride,
        rowByteLength: view.rowByteLength
      }) as GraphDataView<Format>;
    // Read and publish scheduled clock words as integers so the generation step cannot contract.
    const windowWordType = props.schedule ? 'u32' : 'f32';
    const departureTimeExpression = props.schedule
      ? 'getScheduledDepartureWord(window[windowOffset], window[windowOffset + 1u], index)'
      : 'window[windowOffset] + f32(index) * window[windowOffset + 1u]';
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-window`,
        operation: OPERATION,
        variant: 'departure-window',
        invocationCount: windowInvocationCount,
        bindings: [
          {name: 'window', view: props.window, type: windowWordType, access: 'read'},
          {name: 'initialState', view: props.initialState, type: 'u32', access: 'read'},
          {name: 'departures', view: departures, type: windowWordType, access: 'read_write'},
          {name: 'endpoints', view: endpoints, type: 'u32', access: 'read_write'}
        ],
        declarations: props.schedule ? SCHEDULED_DEPARTURE_WINDOW_WGSL : undefined,
        // The routing's destination is unused here: every state's arrival is read afterwards.
        body: `if (index < ${departureCount}u) { departures[departuresOffset + index * ${parameterStride}u] = ${departureTimeExpression}; }
if (index == 0u) { endpoints[endpointsOffset] = initialState[initialStateOffset]; endpoints[endpointsOffset + 1u] = 0u; }`
      })
    ];
    for (let departureIndex = 0; departureIndex < departureCount; departureIndex++) {
      const routingId = `${id}-routing-${departureIndex}`;
      const departure = slice(departures, departureIndex * parameterStride, 1);
      const labels = slice(arrivals, departureIndex * stateStride, stateCount);
      const summary = slice(summaries, departureIndex * parameterStride, ROUTING_SUMMARY_LENGTH);
      nodes.push(
        createNetworkTimeRoutingElapsedNode(
          graph,
          routingId,
          {...props, endpoints, departure},
          predecessors,
          labels,
          summary,
          false
        )
      );
    }
    const percentileCount = props.percentiles.length;
    const ranks = props.percentiles.map(percentile =>
      getNetworkTravelTimePercentileRank(percentile, departureCount)
    );
    // Subtraction and clamping are monotone for one departure, so convert its minimum once.
    // As in standalone routing, the finite guard leaves every unreachable label at +Infinity.
    const arrivalToElapsed = props.schedule
      ? `best = max(0.0, best - departures[departuresOffset + departure * ${parameterStride}u]); `
      : '';
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-percentiles`,
        operation: OPERATION,
        variant: 'nearest-rank',
        invocationCount: props.vertexCount,
        bindings: [
          {name: 'stateVertices', view: props.stateVertices, type: 'u32', access: 'read'},
          {name: 'arrivals', view: arrivals, type: 'f32', access: 'read'},
          {name: 'departures', view: departures, type: 'f32', access: 'read'},
          {name: 'summaries', view: summaries, type: 'u32', access: 'read'},
          {name: 'travelTimes', view: output.travelTimes, type: 'f32', access: 'read_write'},
          ...(output.reachedCounts
            ? [
                {
                  name: 'reachedCounts',
                  view: output.reachedCounts,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : []),
          ...(output.status
            ? [
                {
                  name: 'status',
                  view: output.status,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        declarations: `${IS_FINITE_VALUE_WGSL}
const RANKS = array<u32, ${percentileCount}>(${ranks.map(rank => `${rank}u`).join(',')});`,
        // Insertion sort of at most 60 values. Infinity (unreached or invalid run) sorts last.
        body: `var infinityBits = 0x7f800000u; let infinity = bitcast<f32>(infinityBits);
var values: array<f32, ${departureCount}>;
var reached = 0u;
${output.status ? '' : 'var complete = true;'}
for (var departure = 0u; departure < ${departureCount}u; departure++) {
  var best = infinity;
  ${output.status ? '' : `complete = complete && summaries[summariesOffset + departure * ${parameterStride}u] != 0u && summaries[summariesOffset + departure * ${parameterStride}u + 1u] != 0u;`}
  if ((summaries[summariesOffset + departure * ${parameterStride}u] & 1u) != 0u) {
    for (var state = 0u; state < ${stateCount}u; state++) {
      if (stateVertices[stateVerticesOffset + state] == index) {
        let arrival = arrivals[arrivalsOffset + departure * ${stateStride}u + state];
        best = min(best, arrival);
      }
    }
  }
  if (isFiniteValue(best)) { ${arrivalToElapsed}reached++; }
  var slot = departure;
  while (slot > 0u && values[slot - 1u] > best) { values[slot] = values[slot - 1u]; slot--; }
  values[slot] = best;
}
${
  output.status
    ? ''
    : `if (!complete) {
  for (var column = 0u; column < ${percentileCount}u; column++) { travelTimes[travelTimesOffset + index * ${percentileCount}u + column] = bitcast<f32>(0x7fc00000u | (index & 0u)); }
  ${output.reachedCounts ? 'reachedCounts[reachedCountsOffset + index] = 0u;' : ''}
  return;
}`
}
for (var column = 0u; column < ${percentileCount}u; column++) { travelTimes[travelTimesOffset + index * ${percentileCount}u + column] = values[RANKS[column] - 1u]; }
${output.reachedCounts ? 'reachedCounts[reachedCountsOffset + index] = reached;' : ''}
${
  output.status
    ? `if (index == 0u) { for (var departure = 0u; departure < ${departureCount}u; departure++) { status[statusOffset + 2u * departure] = summaries[summariesOffset + departure * ${parameterStride}u]; status[statusOffset + 2u * departure + 1u] = summaries[summariesOffset + departure * ${parameterStride}u + 1u]; } }`
    : ''
}`
      })
    );
    return nodes;
  }
}

function snapshotNetworkTravelTimePercentilesProps(
  originalProps: GPUNetworkTravelTimePercentilesProps
) {
  const settings = captureConstructionFields(originalProps, [
    'id',
    'stateVertices',
    'transitions',
    'costs',
    'initialState',
    'window',
    'vertexCount',
    'departureCount',
    'percentiles',
    'costModel',
    'schedule',
    'maximumRelaxations',
    'samplesPerTransition',
    'waitingPolicy',
    'output'
  ]);
  return Object.freeze({
    ...settings,
    schedule:
      settings.schedule === undefined
        ? undefined
        : snapshotNetworkTimeRoutingSchedule(
            settings.id ?? 'network-travel-time-percentiles',
            settings.schedule
          ),
    percentiles: Object.freeze(Array.from(settings.percentiles)),
    output: captureConstructionFields(settings.output, ['travelTimes', 'reachedCounts', 'status'])
  });
}
