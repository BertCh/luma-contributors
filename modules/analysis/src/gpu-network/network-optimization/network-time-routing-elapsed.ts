// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUNetworkTimeRoutingProps} from './gpu-network-time-routing';
import {getNetworkTimeRoutingScheduleWGSL} from './time-routing-schedule/network-time-routing-schedule-wgsl';

const SOLVE_WORKGROUP_SIZE = 64;

type NetworkTimeRoutingInputs = Pick<
  GPUNetworkTimeRoutingProps,
  | 'stateVertices'
  | 'transitions'
  | 'costs'
  | 'costModel'
  | 'samplesPerTransition'
  | 'maximumRelaxations'
  | 'schedule'
  | 'endpoints'
  | 'departure'
>;

/** Checks the cooperative dispatch and bindings before declaring standalone scratch. @internal */
export function preflightNetworkTimeRouting<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUNetworkTimeRoutingProps
): void {
  const {output, schedule} = props;
  preflightWGSLKernelNode(graph, {
    id,
    operation: 'GPUNetworkTimeRouting',
    invocationCount: SOLVE_WORKGROUP_SIZE,
    workgroupSize: SOLVE_WORKGROUP_SIZE,
    guardIndex: false,
    bindings: getNetworkTimeRoutingSolveBindings(
      props,
      output.predecessorTransitions,
      schedule ? 'arrivals' : 'elapsed',
      schedule ? output.arrivals : (output.elapsedTimes ?? output.arrivals),
      output.summary
    )
  });
}

function getNetworkTimeRoutingSolveBindings(
  props: NetworkTimeRoutingInputs,
  predecessors: GraphDataView<'uint32'>,
  timesName: 'arrivals' | 'elapsed',
  times: GraphDataView<'float32'>,
  summary: GraphDataView<'uint32'>
): WGSLKernelBinding[] {
  return [
    {name: 'vertices', view: props.stateVertices, type: 'u32', access: 'read'},
    {name: 'transitions', view: props.transitions, type: 'u32', access: 'read'},
    {name: 'costs', view: props.costs, type: 'f32', access: 'read'},
    {name: 'endpoints', view: props.endpoints, type: 'u32', access: 'read'},
    {name: 'departure', view: props.departure, type: 'f32', access: 'read'},
    {name: timesName, view: times, type: 'f32', access: 'read_write'},
    {name: 'predecessors', view: predecessors, type: 'u32', access: 'read_write'},
    {name: 'summary', view: summary, type: 'u32', access: 'read_write'}
  ];
}

/** Cooperative solve. Each transition commits before the next, preserving sweeps. */
export function createNetworkTimeRoutingElapsedNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: NetworkTimeRoutingInputs,
  predecessors: GraphDataView<'uint32'>,
  times: GraphDataView<'float32'>,
  summary: GraphDataView<'uint32'>,
  countsIterations: boolean
) {
  const stateCount = props.stateVertices.length;
  const transitionCount = props.transitions.length;
  const sampleCount = props.samplesPerTransition ?? 1;
  const workgroupSize = SOLVE_WORKGROUP_SIZE;
  const {schedule} = props;
  const timesName = schedule ? 'arrivals' : 'elapsed';
  const maximumIterations = schedule?.maximumIterations ?? props.maximumRelaxations ?? stateCount;
  // Elapsed-only percentile solves also retain the original nested bare-ID diagnostic.
  const nodeId =
    graph.device.limits.maxStorageBuffersPerShaderStage < 8
      ? id
      : `${id}-${schedule ? 'scheduled' : 'elapsed'}`;
  return createWGSLKernelNode<Parameters>(graph, {
    id: nodeId,
    operation: 'GPUNetworkTimeRouting',
    variant: schedule?.kind ?? 'cooperative-elapsed',
    invocationCount: workgroupSize,
    workgroupSize,
    // Every lane participates in barriers; a local-index early return is nonuniform.
    guardIndex: false,
    bindings: getNetworkTimeRoutingSolveBindings(props, predecessors, timesName, times, summary),
    declarations: `${IS_FINITE_VALUE_WGSL}
var<workgroup> labels: array<f32, ${stateCount}>;
var<workgroup> parents: array<u32, ${stateCount}>;
var<workgroup> invalid: atomic<u32>;
var<workgroup> changed: atomic<u32>;
var<workgroup> running: u32;
var<workgroup> valid: u32;
var<workgroup> converged: u32;
var<workgroup> iterations: u32;
${
  schedule
    ? getNetworkTimeRoutingScheduleWGSL(schedule.kind)
    : `fn elapsedArrival(edge: u32, time: f32, origin: f32) -> f32 {
${
  props.costModel === 'piecewise-arrival'
    ? `
  let base = costsOffset + 2u * edge * ${sampleCount}u;
  let firstTime = costs[base] - origin;
  if (time <= firstTime) { return costs[base + 1u] - origin; }
  for (var sample = 1u; sample < ${sampleCount}u; sample++) {
    let right = base + 2u * sample;
    if (time <= costs[right] - origin) {
      let fraction = (time - (costs[right - 2u] - origin)) / (costs[right] - costs[right - 2u]);
      let leftDuration = max(0.0, costs[right - 1u] - costs[right - 2u]);
      let rightDuration = max(0.0, costs[right + 1u] - costs[right]);
      return time + max(0.0, mix(leftDuration, rightDuration, fraction));
    }
  }
  let last = base + 2u * (${sampleCount}u - 1u);
  return time + max(0.0, costs[last + 1u] - costs[last]);
`
    : `
  let base = costs[costsOffset + 2u * edge];
  let slope = costs[costsOffset + 2u * edge + 1u];
  let durationAtOrigin = base + slope * origin;
  return time + durationAtOrigin + slope * time;
`
}
}`
}`,
    body: `var infinityBits = 0x7f800000u; let infinity = bitcast<f32>(infinityBits);
let origin = departure[departureOffset];
let initial = endpoints[endpointsOffset];
if (index == 0u) {
  atomicStore(&invalid, select(1u, 0u, initial < ${stateCount}u && isFiniteValue(origin) && origin >= 0.0));
  valid = 0u; converged = 0u; iterations = 0u; running = 0u;
}
for (var state = index; state < ${stateCount}u; state += ${workgroupSize}u) { labels[state] = select(infinity, ${schedule ? 'origin' : '0.0'}, state == initial); parents[state] = 0xffffffffu; }
workgroupBarrier();
for (var edge = index; edge < ${transitionCount}u; edge += ${workgroupSize}u) {
  if (transitions[transitionsOffset + 2u * edge] >= ${stateCount}u || transitions[transitionsOffset + 2u * edge + 1u] >= ${stateCount}u) { atomicStore(&invalid, 1u); }
  ${
    schedule
      ? 'if (!isScheduledCostValid(edge)) { atomicStore(&invalid, 1u); }'
      : props.costModel === 'piecewise-arrival'
        ? `
  var previousDeparture = -1.0; var previousArrival = -1.0;
  for (var sample = 0u; sample < ${sampleCount}u; sample++) {
    let offset = costsOffset + 2u * (edge * ${sampleCount}u + sample);
    let sampleDeparture = costs[offset]; let sampleArrival = costs[offset + 1u];
    if (!isFiniteValue(sampleDeparture) || !isFiniteValue(sampleArrival) || sampleDeparture < 0.0 || sampleDeparture <= previousDeparture || sampleArrival < sampleDeparture || sampleArrival < previousArrival) { atomicStore(&invalid, 1u); }
    previousDeparture = sampleDeparture; previousArrival = sampleArrival;
  }`
        : `
  let base = costs[costsOffset + 2u * edge]; let slope = costs[costsOffset + 2u * edge + 1u];
  if (!isFiniteValue(base) || !isFiniteValue(slope) || base < 0.0 || slope < 0.0) { atomicStore(&invalid, 1u); }`
  }
}
workgroupBarrier();
if (index == 0u) { valid = 1u - atomicLoad(&invalid); running = valid; }
for (var round = 0u; round < ${maximumIterations}u; round++) {
  if (workgroupUniformLoad(&running) == 0u) { break; }
  if (index == 0u) { atomicStore(&changed, 0u); iterations++; }
  workgroupBarrier();
  for (var edge = 0u; edge < ${transitionCount}u; edge++) {
    let source = transitions[transitionsOffset + 2u * edge];
    let targetState = transitions[transitionsOffset + 2u * edge + 1u];
    if (index == targetState % ${workgroupSize}u && isFiniteValue(labels[source]) && atomicLoad(&invalid) == 0u${schedule ? ' && labels[source] <= scheduleClosingTime(edge)' : ''}) {
      let candidate = ${schedule ? 'scheduledArrival(edge, labels[source])' : 'elapsedArrival(edge, labels[source], origin)'};
      if (!isFiniteValue(candidate)) { atomicStore(&invalid, 1u); }
      else if (candidate < labels[targetState]) { labels[targetState] = candidate; parents[targetState] = edge; atomicStore(&changed, 1u); }
    }
    workgroupBarrier();
  }
  if (index == 0u) {
    if (atomicLoad(&invalid) != 0u) { valid = 0u; running = 0u; }
    else if (atomicLoad(&changed) == 0u) { converged = 1u; running = 0u; }
  }
}
workgroupBarrier();
for (var state = index; state < ${stateCount}u; state += ${workgroupSize}u) {
  ${timesName}[${timesName}Offset + state] = select(infinity, labels[state], valid != 0u);
  predecessors[predecessorsOffset + state] = select(0xffffffffu, parents[state], valid != 0u);
}
if (index == 0u) {
  var best = infinity; var bestState = 0xffffffffu;
  for (var state = 0u; state < ${stateCount}u; state++) {
    if (valid != 0u && vertices[verticesOffset + state] == endpoints[endpointsOffset + 1u] && labels[state] < best) { best = labels[state]; bestState = state; }
  }
  summary[summaryOffset] = valid; summary[summaryOffset + 1u] = converged;
  summary[summaryOffset + 2u] = bestState; summary[summaryOffset + 3u] = bitcast<u32>(select(infinity, ${schedule ? 'best' : 'origin + best'}, bestState != 0xffffffffu));
  ${countsIterations ? 'summary[summaryOffset + 4u] = iterations;' : ''}
}`
  });
}
