// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {TIME_WORDS_WGSL} from '../time-window-filter/time-words';
import type {
  GPUStreamingWindowAggregationProps,
  StreamingWindowValueFormat
} from './gpu-streaming-window-aggregation';
import {GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT} from './streaming-window-parameters';

const FRAME_FLAG_COUNT = 3;
const OPERATION = 'GPUStreamingWindowAggregation';
// The shared dispatch guard represents its exclusive linear workgroup limit in uint32.
export const MINIMUM_WORKGROUP_SIZE = 2;

export const FRAME_FLAGS_WGSL = /* wgsl */ `
const WINDOW_VALIDITY: u32 = 0u;
const BATCH_INVALID: u32 = 1u;
const RESIDENT_OVERFLOW: u32 = 2u;

fn isFrameInputValid() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 1u &&
    atomicLoad(&frameFlags[frameFlagsOffset + BATCH_INVALID]) == 0u;
}

fn hasResidentOverflow() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW]) != 0u;
}
`;

export const PARAMETERS_WGSL = /* wgsl */ `
fn getWindowStart() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}

fn getWindowEnd() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isReset() -> bool {
  return parameters[parametersOffset + 4u] == 1u;
}
`;

const SUMMARY_WGSL = /* wgsl */ `
const SUMMARY_WORD_COUNT: u32 = ${GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT}u;

struct GroupSummary {
  count: u32,
  sum: vec3<u32>,
  sumOfSquares: vec3<u32>,
  minimum: i32,
  maximum: i32,
  earliest: vec2<u32>,
}

fn getGroupSummary(groupIndex: u32) -> GroupSummary {
  let base = summaryWordsOffset + groupIndex * SUMMARY_WORD_COUNT;
  return GroupSummary(
    summaryWords[base],
    vec3<u32>(summaryWords[base + 1u], summaryWords[base + 2u], summaryWords[base + 3u]),
    vec3<u32>(summaryWords[base + 4u], summaryWords[base + 5u], summaryWords[base + 6u]),
    bitcast<i32>(summaryWords[base + 7u]),
    bitcast<i32>(summaryWords[base + 8u]),
    vec2<u32>(summaryWords[base + 9u], summaryWords[base + 10u])
  );
}
`;

export const GROUP_ROWS_WGSL = /* wgsl */ `
override BATCH_ROW_CAPACITY: u32;
override RESIDENT_ROW_CAPACITY: u32;

fn getBatchTime(rowIndex: u32) -> vec2<u32> {
  let base = timestampsOffset + rowIndex * 2u;
  return vec2<u32>(timestamps[base], timestamps[base + 1u]);
}

fn getRetainedTime(base: u32) -> vec2<u32> {
  return vec2<u32>(residentWords[base], residentWords[base + 1u]);
}
`;

const UPDATE_WGSL = /* wgsl */ `
fn addGroupExtrema(
  statistics: ptr<function, GroupSummary>,
  isFirst: bool,
  time: vec2<u32>,
  value: i32
) {
  (*statistics).minimum = select(min((*statistics).minimum, value), value, isFirst);
  (*statistics).maximum = select(max((*statistics).maximum, value), value, isFirst);
  if (isFirst || timeWordsCompare(time, (*statistics).earliest) < 0i) {
    (*statistics).earliest = time;
  }
}

fn putGroupSummary(groupIndex: u32, statistics: GroupSummary) {
  let base = summaryWordsOffset + groupIndex * SUMMARY_WORD_COUNT;
  summaryWords[base] = statistics.count;
  summaryWords[base + 1u] = statistics.sum.x;
  summaryWords[base + 2u] = statistics.sum.y;
  summaryWords[base + 3u] = statistics.sum.z;
  summaryWords[base + 4u] = statistics.sumOfSquares.x;
  summaryWords[base + 5u] = statistics.sumOfSquares.y;
  summaryWords[base + 6u] = statistics.sumOfSquares.z;
  summaryWords[base + 7u] = bitcast<u32>(statistics.minimum);
  summaryWords[base + 8u] = bitcast<u32>(statistics.maximum);
  summaryWords[base + 9u] = statistics.earliest.x;
  summaryWords[base + 10u] = statistics.earliest.y;
}

fn putRetainedRow(base: u32, time: vec2<u32>, value: i32) {
  residentWords[base] = time.x;
  residentWords[base + 1u] = time.y;
  residentWords[base + 2u] = bitcast<u32>(value);
}

fn toSignedSumWords(value: i32) -> vec3<u32> {
  let extension = select(0u, 0xffffffffu, value < 0i);
  return vec3<u32>(bitcast<u32>(value), extension, extension);
}

fn toSquareSumWords(value: i32) -> vec3<u32> {
  let bits = bitcast<u32>(value);
  // Use unsigned modular negation so the magnitude of INT32_MIN is representable.
  let magnitude = select(bits, 0u - bits, value < 0i);
  let wide = multiplyUint32Wide(magnitude, magnitude);
  // The multiply helper returns (high, low), while fixed-point words are low-first.
  return vec3<u32>(wide.y, wide.x, 0u);
}
`;

export function getStreamingWindowWorkgroupSize<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  groupCount: number
): number {
  const {maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupSizeX} = graph.device.limits;
  const groupWorkgroupLimit = Math.min(
    getAutomaticWGSLKernelWorkgroupSize(groupCount),
    maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'minimum workgroupSize',
    MINIMUM_WORKGROUP_SIZE,
    groupWorkgroupLimit,
    'device workgroup limit'
  );
  return 2 ** Math.floor(Math.log2(groupWorkgroupLimit));
}

export const PREPARE_WINDOW_WGSL = /* wgsl */ `
let start = getWindowStart();
let end = getWindowEnd();
let resetWord = parameters[parametersOffset + 4u];
var usable = resetWord <= 1u && timeWordsCompare(start, end) <= 0i;
if (!isReset()) {
  let previousStart = vec2<u32>(windowState[windowStateOffset], windowState[windowStateOffset + 1u]);
  let previousEnd = vec2<u32>(windowState[windowStateOffset + 2u], windowState[windowStateOffset + 3u]);
  usable = usable && windowState[windowStateOffset + 4u] == 1u &&
    timeWordsCompare(start, previousStart) >= 0i && timeWordsCompare(end, previousEnd) >= 0i;
}
atomicStore(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY], u32(usable));
atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 0u);
atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 0u);
`;

export const COMMIT_WINDOW_STATE_WGSL = /* wgsl */ `
if (complete) {
  let start = getWindowStart();
  let end = getWindowEnd();
  windowState[windowStateOffset] = start.x;
  windowState[windowStateOffset + 1u] = start.y;
  windowState[windowStateOffset + 2u] = end.x;
  windowState[windowStateOffset + 3u] = end.y;
  windowState[windowStateOffset + 4u] = 1u;
}`;

export function createStreamingWindowNodes<
  Parameters,
  ValueFormat extends StreamingWindowValueFormat
>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUStreamingWindowAggregationProps<ValueFormat>>
): GPUCommandNode<Parameters>[] {
  const {groupCount, batchRowCapacity, residentRowCapacity, state, output} = props;
  const groupWorkgroupSize = getStreamingWindowWorkgroupSize(graph, id, groupCount);
  const frame = createTransientView(graph, `${id}-frame`, 'uint32', FRAME_FLAG_COUNT);
  const frameBinding = getWGSLKernelBinding('frameFlags', frame, 'atomic');
  const parametersBinding = getWGSLKernelBinding('parameters', props.parameters);
  const batchBindings = [
    getWGSLKernelBinding('timestamps', props.timestamps),
    getWGSLKernelBinding('batchRowCounts', props.batchRowCounts),
    ...(props.mask ? [getWGSLKernelBinding('batchMask', props.mask)] : [])
  ];
  const skipMasked = props.mask
    ? 'if (batchMask[batchMaskOffset + batchIndex] == 0u) { continue; }'
    : '';
  const groupConstants = {
    BATCH_ROW_CAPACITY: batchRowCapacity,
    RESIDENT_ROW_CAPACITY: residentRowCapacity
  };
  const frameDeclarations = FRAME_FLAGS_WGSL + PARAMETERS_WGSL + TIME_WORDS_WGSL;
  const groupDeclarations = frameDeclarations + SUMMARY_WGSL + GROUP_ROWS_WGSL;

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('windowState', state.window),
        frameBinding
      ],
      invocationCount: 1,
      workgroupSize: MINIMUM_WORKGROUP_SIZE,
      declarations: frameDeclarations,
      body: PREPARE_WINDOW_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-preflight`,
      operation: OPERATION,
      bindings: [
        ...batchBindings,
        parametersBinding,
        getWGSLKernelBinding('residentWords', state.rows),
        getWGSLKernelBinding('summaryWords', state.summary),
        frameBinding
      ],
      invocationCount: groupCount,
      workgroupSize: groupWorkgroupSize,
      constants: groupConstants,
      declarations: groupDeclarations,
      body: /* wgsl */ `
// Every group checks the same stable window flag. A concurrent group marking a bad batch
// must not suppress this group's independent capacity and validity checks.
if (atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 0u) { return; }
let batchCount = batchRowCounts[batchRowCountsOffset + index];
if (batchCount > BATCH_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  return;
}

let start = getWindowStart();
let end = getWindowEnd();
var survivingCount = 0u;
if (!isReset()) {
  let previous = getGroupSummary(index);
  survivingCount = previous.count;
  if (previous.count != 0u && timeWordsCompare(previous.earliest, start) < 0i) {
    let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
    for (var slot = 0u; slot < previous.count; slot++) {
      let time = getRetainedTime(residentBase + slot * 3u);
      survivingCount -= u32(timeWordsCompare(time, start) < 0i);
    }
  }
}
var incomingCount = 0u;
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${skipMasked}
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, end) > 0i) {
    atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  } else if (timeWordsCompare(time, start) >= 0i) {
    incomingCount++;
  }
}
if (survivingCount + incomingCount > RESIDENT_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 1u);
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-update`,
      operation: OPERATION,
      bindings: [
        ...batchBindings,
        getWGSLKernelBinding('inputValues', props.values),
        parametersBinding,
        getWGSLKernelBinding('residentWords', state.rows, 'read_write'),
        getWGSLKernelBinding('summaryWords', state.summary, 'read_write'),
        frameBinding
      ],
      invocationCount: groupCount,
      workgroupSize: groupWorkgroupSize,
      constants: groupConstants,
      declarations: groupDeclarations + FIXED_POINT_WGSL + UINT64_WGSL + UPDATE_WGSL,
      body: /* wgsl */ `
if (!isFrameInputValid() || hasResidentOverflow()) { return; }

let start = getWindowStart();
let batchCount = batchRowCounts[batchRowCountsOffset + index];
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
var statistics = GroupSummary(0u, vec3<u32>(0u), vec3<u32>(0u), 0i, 0i, vec2<u32>(0u));

if (!isReset()) {
  statistics = getGroupSummary(index);
  let previousCount = statistics.count;
  let expires = previousCount != 0u && timeWordsCompare(statistics.earliest, start) < 0i;
  if (!expires && batchCount == 0u) { return; }
  if (expires) {
    // The retained prefix is in arrival order. Pack survivors to the left; the destination
    // cannot overtake the current read slot. Recompute extrema only for a group with expiration.
    statistics.count = 0u;
    for (var slot = 0u; slot < previousCount; slot++) {
      let sourceBase = residentBase + slot * 3u;
      let time = getRetainedTime(sourceBase);
      let value = bitcast<i32>(residentWords[sourceBase + 2u]);
      if (timeWordsCompare(time, start) < 0i) {
        statistics.sum = addFixedPoint(statistics.sum, negateFixedPoint(toSignedSumWords(value)));
        statistics.sumOfSquares = addFixedPoint(statistics.sumOfSquares, negateFixedPoint(toSquareSumWords(value)));
      } else {
        addGroupExtrema(&statistics, statistics.count == 0u, time, value);
        if (statistics.count != slot) {
          putRetainedRow(residentBase + statistics.count * 3u, time, value);
        }
        statistics.count++;
      }
    }
    if (statistics.count == 0u) {
      statistics.minimum = 0i;
      statistics.maximum = 0i;
      statistics.earliest = vec2<u32>(0u);
    }
  }
}

for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${skipMasked}
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, start) < 0i) { continue; }
  let value = inputValues[inputValuesOffset + batchIndex];
  putRetainedRow(residentBase + statistics.count * 3u, time, value);
  addGroupExtrema(&statistics, statistics.count == 0u, time, value);
  statistics.count++;
  statistics.sum = addFixedPoint(statistics.sum, toSignedSumWords(value));
  statistics.sumOfSquares = addFixedPoint(statistics.sumOfSquares, toSquareSumWords(value));
}
putGroupSummary(index, statistics);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-commit-window`,
      operation: OPERATION,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('windowState', state.window, 'read_write'),
        frameBinding,
        getWGSLKernelBinding('statusComplete', output.status.complete, 'read_write'),
        getWGSLKernelBinding(
          'statusCandidateOverflow',
          output.status.candidateOverflow,
          'read_write'
        ),
        getWGSLKernelBinding('statusValidity', output.status.validity, 'read_write')
      ],
      invocationCount: 1,
      workgroupSize: MINIMUM_WORKGROUP_SIZE,
      declarations: frameDeclarations,
      body: /* wgsl */ `
let usable = isFrameInputValid();
let candidateOverflow = hasResidentOverflow();
let complete = usable && !candidateOverflow;
${COMMIT_WINDOW_STATE_WGSL}
statusComplete[statusCompleteOffset] = u32(complete);
statusCandidateOverflow[statusCandidateOverflowOffset] = u32(candidateOverflow);
statusValidity[statusValidityOffset] = u32(usable);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('windowState', state.window),
        getWGSLKernelBinding('summaryWords', state.summary),
        getWGSLKernelBinding('groupCountOut', output.count, 'read_write'),
        getWGSLKernelBinding('groupSumOut', output.sum, 'read_write'),
        getWGSLKernelBinding('groupSumOfSquaresOut', output.sumOfSquares, 'read_write'),
        getWGSLKernelBinding('groupMinimumOut', output.minimum, 'read_write'),
        getWGSLKernelBinding('groupMaximumOut', output.maximum, 'read_write'),
        getWGSLKernelBinding('groupValidityOut', output.validity, 'read_write')
      ],
      invocationCount: groupCount,
      workgroupSize: groupWorkgroupSize,
      declarations: SUMMARY_WGSL,
      body: /* wgsl */ `
var statistics = GroupSummary(0u, vec3<u32>(0u), vec3<u32>(0u), 0i, 0i, vec2<u32>(0u));
if (windowState[windowStateOffset + 4u] == 1u) {
  statistics = getGroupSummary(index);
}
groupCountOut[groupCountOutOffset + index] = statistics.count;
let sumBase = groupSumOutOffset + index * 3u;
groupSumOut[sumBase] = statistics.sum.x;
groupSumOut[sumBase + 1u] = statistics.sum.y;
groupSumOut[sumBase + 2u] = statistics.sum.z;
let squareBase = groupSumOfSquaresOutOffset + index * 3u;
groupSumOfSquaresOut[squareBase] = statistics.sumOfSquares.x;
groupSumOfSquaresOut[squareBase + 1u] = statistics.sumOfSquares.y;
groupSumOfSquaresOut[squareBase + 2u] = statistics.sumOfSquares.z;
groupMinimumOut[groupMinimumOutOffset + index] = statistics.minimum;
groupMaximumOut[groupMaximumOutOffset + index] = statistics.maximum;
groupValidityOut[groupValidityOutOffset + index] = u32(statistics.count != 0u);
`
    })
  ];
}
