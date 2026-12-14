// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {TIME_WORDS_WGSL} from '../time-window-filter/time-words';
import type {
  GPUStreamingWindowAggregationFloatStatus,
  GPUStreamingWindowAggregationProps,
  StreamingWindowValueFormat
} from './gpu-streaming-window-aggregation';
import {STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL} from './streaming-window-float-accumulator';
import {
  COMMIT_WINDOW_STATE_WGSL,
  FRAME_FLAGS_WGSL,
  getStreamingWindowWorkgroupSize,
  GROUP_ROWS_WGSL,
  MINIMUM_WORKGROUP_SIZE,
  PARAMETERS_WGSL,
  PREPARE_WINDOW_WGSL
} from './streaming-window-kernels';
import {GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT} from './streaming-window-parameters';

// Three shared flags, two float-route diagnostics, and a snapshot of the five input words.
const FLOAT_FRAME_WORD_COUNT = 10;

const FLOAT_FLAGS_WGSL = /* wgsl */ `
const SUM_OVERFLOW: u32 = 3u;
const INVALID_COUNT: u32 = 4u;
const FRAME_START_LOW: u32 = 5u;
const FRAME_START_HIGH: u32 = 6u;
const FRAME_END_LOW: u32 = 7u;
const FRAME_END_HIGH: u32 = 8u;
const FRAME_RESET: u32 = 9u;

fn canCommitFrame() -> bool {
  return isFrameInputValid() && !hasResidentOverflow() &&
    atomicLoad(&frameFlags[frameFlagsOffset + SUM_OVERFLOW]) == 0u;
}
`;

const FLOAT_FRAME_PARAMETERS_WGSL = /* wgsl */ `
fn getWindowStart() -> vec2<u32> {
  return vec2<u32>(atomicLoad(&frameFlags[frameFlagsOffset + FRAME_START_LOW]),
                  atomicLoad(&frameFlags[frameFlagsOffset + FRAME_START_HIGH]));
}

fn getWindowEnd() -> vec2<u32> {
  return vec2<u32>(atomicLoad(&frameFlags[frameFlagsOffset + FRAME_END_LOW]),
                  atomicLoad(&frameFlags[frameFlagsOffset + FRAME_END_HIGH]));
}

fn isReset() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + FRAME_RESET]) == 1u;
}
`;

const FLOAT_SUMMARY_WGSL = /* wgsl */ `
const FLOAT_SUMMARY_WORD_COUNT: u32 = ${GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT}u;
const UNCHANGED_GROUP: u32 = 0xffffffffu;

fn hasExpiredRows(summaryBase: u32, start: vec2<u32>) -> bool {
  let earliest = vec2<u32>(summaryWords[summaryBase + 5u], summaryWords[summaryBase + 6u]);
  return summaryWords[summaryBase] != 0u && timeWordsCompare(earliest, start) < 0i;
}
`;

const FLOAT_STATISTICS_WGSL = /* wgsl */ `
struct FloatExtrema {
  count: u32,
  minimum: u32,
  maximum: u32,
  earliest: vec2<u32>,
}

fn includeObservation(extrema: ptr<function, FloatExtrema>, time: vec2<u32>, bits: u32) {
  let isFirst = (*extrema).count == 0u;
  if (isFirst || getOrderedKeyFromBits(bits) < getOrderedKeyFromBits((*extrema).minimum)) {
    (*extrema).minimum = bits;
  }
  if (isFirst || getOrderedKeyFromBits(bits) > getOrderedKeyFromBits((*extrema).maximum)) {
    (*extrema).maximum = bits;
  }
  if (isFirst || timeWordsCompare(time, (*extrema).earliest) < 0i) {
    (*extrema).earliest = time;
  }
  (*extrema).count++;
}
`;

export function createFloatingStreamingWindowNodes<
  Parameters,
  ValueFormat extends StreamingWindowValueFormat
>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUStreamingWindowAggregationProps<ValueFormat>>,
  status: GPUStreamingWindowAggregationFloatStatus
): GPUCommandNode<Parameters>[] {
  const {groupCount, batchRowCapacity, residentRowCapacity, state, output} = props;
  const groupWorkgroupSize = getStreamingWindowWorkgroupSize(graph, id, groupCount);
  const trialWordCount = groupCount * GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'float trial summary',
    trialWordCount * Uint32Array.BYTES_PER_ELEMENT,
    'reduce groupCount'
  );
  const frame = createTransientView(graph, `${id}-frame`, 'uint32', FLOAT_FRAME_WORD_COUNT);
  const trial = createTransientView(graph, `${id}-trial`, 'uint32', trialWordCount);
  const frameBinding = getWGSLKernelBinding('frameFlags', frame, 'atomic');
  const batchBindings = [
    getWGSLKernelBinding('timestamps', props.timestamps),
    getWGSLKernelBinding('batchRowCounts', props.batchRowCounts),
    // Read and write the float32 ports as words so subnormals and signed zero are preserved.
    {...getWGSLKernelBinding('inputValues', props.values), type: 'u32' as const},
    ...(props.mask ? [getWGSLKernelBinding('batchMask', props.mask)] : [])
  ];
  const skipMasked = props.mask
    ? 'if (batchMask[batchMaskOffset + batchIndex] == 0u) { continue; }'
    : '';
  const frameDeclarations = FRAME_FLAGS_WGSL + FLOAT_FLAGS_WGSL + TIME_WORDS_WGSL;
  const groupDeclarations =
    frameDeclarations +
    FLOAT_FRAME_PARAMETERS_WGSL +
    FLOAT_SUMMARY_WGSL +
    GROUP_ROWS_WGSL +
    IS_FINITE_VALUE_BITS_WGSL;
  const groupDispatch = {
    operation: 'GPUStreamingWindowAggregation',
    variant: 'float32',
    invocationCount: groupCount,
    workgroupSize: groupWorkgroupSize,
    constants: {BATCH_ROW_CAPACITY: batchRowCapacity, RESIDENT_ROW_CAPACITY: residentRowCapacity}
  };
  const singleDispatch = {
    operation: 'GPUStreamingWindowAggregation',
    variant: 'float32',
    invocationCount: 1,
    workgroupSize: MINIMUM_WORKGROUP_SIZE
  };

  return [
    createWGSLKernelNode(graph, {
      ...singleDispatch,
      id: `${id}-prepare`,
      bindings: [
        getWGSLKernelBinding('parameters', props.parameters),
        getWGSLKernelBinding('windowState', state.window),
        frameBinding
      ],
      declarations: frameDeclarations + PARAMETERS_WGSL,
      body: /* wgsl */ `${PREPARE_WINDOW_WGSL}
atomicStore(&frameFlags[frameFlagsOffset + SUM_OVERFLOW], 0u);
atomicStore(&frameFlags[frameFlagsOffset + INVALID_COUNT], 0u);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_START_LOW], start.x);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_START_HIGH], start.y);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_END_LOW], end.x);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_END_HIGH], end.y);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_RESET], resetWord);
`
    }),
    createWGSLKernelNode(graph, {
      ...groupDispatch,
      id: `${id}-preflight`,
      bindings: [
        ...batchBindings,
        getWGSLKernelBinding('residentWords', state.rows),
        getWGSLKernelBinding('summaryWords', state.summary),
        getWGSLKernelBinding('trialSummary', trial, 'read_write'),
        frameBinding
      ],
      declarations:
        groupDeclarations +
        GET_ORDERED_KEY_FROM_BITS_WGSL +
        STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL +
        FLOAT_STATISTICS_WGSL,
      body: /* wgsl */ `
if (atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 0u) { return; }
let batchCount = batchRowCounts[batchRowCountsOffset + index];
if (batchCount > BATCH_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  return;
}

let start = getWindowStart();
let end = getWindowEnd();
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
let trialBase = trialSummaryOffset + index * FLOAT_SUMMARY_WORD_COUNT;
let reset = isReset();
if (!reset && batchCount == 0u && !hasExpiredRows(summaryBase, start)) {
  trialSummary[trialBase] = UNCHANGED_GROUP;
  return;
}

var extrema: FloatExtrema;
var sum: WindowAccumulator;
var sumOfSquares: WindowAccumulator;
if (!reset) {
  let previousCount = summaryWords[summaryBase];
  // contract-allow: single-invocation each group has at most 256 committed resident slots.
  for (var slot = 0u; slot < previousCount; slot++) {
    let rowBase = residentBase + slot * 3u;
    let time = getRetainedTime(rowBase);
    if (timeWordsCompare(time, start) < 0i) { continue; }
    let bits = residentWords[rowBase + 2u];
    includeObservation(&extrema, time, bits);
    accumulateObservation(&sum, &sumOfSquares, bits);
  }
}

var excludedCount = 0u;
// contract-allow: single-invocation each group has at most 256 checked batch slots.
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${skipMasked}
  let bits = inputValues[inputValuesOffset + batchIndex];
  if (!isFiniteValueBits(bits)) {
    excludedCount++;
    continue;
  }
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, end) > 0i) {
    atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
    continue;
  }
  if (timeWordsCompare(time, start) < 0i) { continue; }
  if (extrema.count < RESIDENT_ROW_CAPACITY) {
    includeObservation(&extrema, time, bits);
    accumulateObservation(&sum, &sumOfSquares, bits);
  } else {
    // Continue validating the rest of the batch even though this group cannot commit.
    extrema.count++;
  }
}
if (excludedCount != 0u) {
  atomicAdd(&frameFlags[frameFlagsOffset + INVALID_COUNT], excludedCount);
}
if (extrema.count > RESIDENT_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 1u);
  return;
}

let sumBits = roundWindowAccumulator(&sum);
let squareBits = roundWindowAccumulator(&sumOfSquares);
if (!isFiniteValueBits(sumBits) || !isFiniteValueBits(squareBits)) {
  atomicStore(&frameFlags[frameFlagsOffset + SUM_OVERFLOW], 1u);
  return;
}
trialSummary[trialBase] = extrema.count;
trialSummary[trialBase + 1u] = sumBits;
trialSummary[trialBase + 2u] = squareBits;
trialSummary[trialBase + 3u] = extrema.minimum;
trialSummary[trialBase + 4u] = extrema.maximum;
trialSummary[trialBase + 5u] = extrema.earliest.x;
trialSummary[trialBase + 6u] = extrema.earliest.y;
`
    }),
    createWGSLKernelNode(graph, {
      ...groupDispatch,
      id: `${id}-update`,
      bindings: [
        ...batchBindings,
        getWGSLKernelBinding('residentWords', state.rows, 'read_write'),
        getWGSLKernelBinding('summaryWords', state.summary, 'read_write'),
        getWGSLKernelBinding('trialSummary', trial),
        frameBinding
      ],
      declarations: groupDeclarations,
      body: /* wgsl */ `
if (!canCommitFrame()) { return; }
let trialBase = trialSummaryOffset + index * FLOAT_SUMMARY_WORD_COUNT;
if (trialSummary[trialBase] == UNCHANGED_GROUP) { return; }

let start = getWindowStart();
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
var writeSlot = 0u;
if (!isReset()) {
  let previousCount = summaryWords[summaryBase];
  if (hasExpiredRows(summaryBase, start)) {
    // contract-allow: single-invocation compact at most 256 committed resident slots per group.
    for (var slot = 0u; slot < previousCount; slot++) {
      let rowBase = residentBase + slot * 3u;
      let time = getRetainedTime(rowBase);
      if (timeWordsCompare(time, start) < 0i) { continue; }
      if (writeSlot != slot) {
        let writeBase = residentBase + writeSlot * 3u;
        residentWords[writeBase] = time.x;
        residentWords[writeBase + 1u] = time.y;
        residentWords[writeBase + 2u] = residentWords[rowBase + 2u];
      }
      writeSlot++;
    }
  } else {
    writeSlot = previousCount;
  }
}
let batchCount = batchRowCounts[batchRowCountsOffset + index];
// contract-allow: single-invocation append from at most 256 checked batch slots per group.
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${skipMasked}
  let bits = inputValues[inputValuesOffset + batchIndex];
  if (!isFiniteValueBits(bits)) { continue; }
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, start) < 0i) { continue; }
  let writeBase = residentBase + writeSlot * 3u;
  residentWords[writeBase] = time.x;
  residentWords[writeBase + 1u] = time.y;
  residentWords[writeBase + 2u] = bits;
  writeSlot++;
}
// contract-allow: single-invocation copy the fixed seven summary words for this group.
for (var word = 0u; word < FLOAT_SUMMARY_WORD_COUNT; word++) {
  summaryWords[summaryBase + word] = trialSummary[trialBase + word];
}
`
    }),
    createWGSLKernelNode(graph, {
      ...singleDispatch,
      id: `${id}-commit-window`,
      bindings: [
        getWGSLKernelBinding('windowState', state.window, 'read_write'),
        frameBinding,
        getWGSLKernelBinding('statusComplete', status.complete, 'read_write'),
        getWGSLKernelBinding('statusCandidateOverflow', status.candidateOverflow, 'read_write'),
        getWGSLKernelBinding('statusValidity', status.validity, 'read_write'),
        getWGSLKernelBinding('statusSumOverflow', status.sumOverflow, 'read_write'),
        getWGSLKernelBinding('statusInvalidCount', status.invalidCount, 'read_write')
      ],
      declarations: frameDeclarations + FLOAT_FRAME_PARAMETERS_WGSL,
      body: /* wgsl */ `
let complete = canCommitFrame();${COMMIT_WINDOW_STATE_WGSL}
statusComplete[statusCompleteOffset] = u32(complete);
statusCandidateOverflow[statusCandidateOverflowOffset] = u32(hasResidentOverflow());
statusValidity[statusValidityOffset] = u32(isFrameInputValid());
statusSumOverflow[statusSumOverflowOffset] = atomicLoad(&frameFlags[frameFlagsOffset + SUM_OVERFLOW]);
statusInvalidCount[statusInvalidCountOffset] = atomicLoad(&frameFlags[frameFlagsOffset + INVALID_COUNT]);
`
    }),
    createWGSLKernelNode(graph, {
      operation: groupDispatch.operation,
      variant: groupDispatch.variant,
      invocationCount: groupCount,
      workgroupSize: groupWorkgroupSize,
      id: `${id}-publish`,
      bindings: [
        getWGSLKernelBinding('windowState', state.window),
        getWGSLKernelBinding('summaryWords', state.summary),
        getWGSLKernelBinding('groupCountOut', output.count, 'read_write'),
        {...getWGSLKernelBinding('groupSumOut', output.sum, 'read_write'), type: 'u32'},
        {
          ...getWGSLKernelBinding('groupSumOfSquaresOut', output.sumOfSquares, 'read_write'),
          type: 'u32'
        },
        {...getWGSLKernelBinding('groupMinimumOut', output.minimum, 'read_write'), type: 'u32'},
        {...getWGSLKernelBinding('groupMaximumOut', output.maximum, 'read_write'), type: 'u32'},
        getWGSLKernelBinding('groupValidityOut', output.validity, 'read_write')
      ],
      declarations: TIME_WORDS_WGSL + FLOAT_SUMMARY_WGSL,
      body: /* wgsl */ `
var count = 0u;
var sumBits = 0u;
var squareBits = 0u;
var minimumBits = 0u;
var maximumBits = 0u;
if (windowState[windowStateOffset + 4u] == 1u) {
  let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
  count = summaryWords[summaryBase];
  sumBits = summaryWords[summaryBase + 1u];
  squareBits = summaryWords[summaryBase + 2u];
  minimumBits = summaryWords[summaryBase + 3u];
  maximumBits = summaryWords[summaryBase + 4u];
}
groupCountOut[groupCountOutOffset + index] = count;
groupSumOut[groupSumOutOffset + index] = sumBits;
groupSumOfSquaresOut[groupSumOfSquaresOutOffset + index] = squareBits;
groupMinimumOut[groupMinimumOutOffset + index] = minimumBits;
groupMaximumOut[groupMaximumOutOffset + index] = maximumBits;
groupValidityOut[groupValidityOutOffset + index] = u32(count != 0u);
`
    })
  ];
}
