// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUGraphVectorView as GraphVectorView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGraphViewChunks,
  isGraphVectorView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH} from './time-window-parameters';
import {
  GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH,
  TIME_WORDS_WGSL,
  type GPUInt64TimeWordRows
} from './time-words';

type Float32Rows = GraphDataView<'float32'> | GraphVectorView<'float32'>;

/**
 * Exact double-single `a >= b`, shared by the mask kernel and the sorted-range kernel so both
 * accept identical rows. Backends with fast-math may reassociate a high-plus-low sum and drop the
 * low parts, so acceptance compares the high parts first and uses the low parts only on ties.
 * @internal
 */
export const FLOAT_TIME_AT_LEAST_WGSL = /* wgsl */ `// Exact double-single a >= b. Backends with fast-math may reassociate the sum above and drop the
// low parts, so acceptance compares the high parts first and uses the low parts only on ties.
fn isTimeAtLeast(aHigh: f32, aLow: f32, bHigh: f32, bLow: f32) -> bool {
  return aHigh > bHigh || (aHigh == bHigh && aLow >= bLow);
}`;

/** Integer comparisons preserve every finite lane, including subnormals on FTZ backends. @internal */
export const FLOAT_TIME_BITS_AT_LEAST_WGSL = /* wgsl */ `
fn getTimeLaneOrderKey(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn isTimeBitsAtLeast(aHigh: u32, aLow: u32, bHigh: u32, bLow: u32) -> bool {
  if ((aHigh & 0x7fffffffu) > 0x7f800000u || (aLow & 0x7fffffffu) > 0x7f800000u ||
      (bHigh & 0x7fffffffu) > 0x7f800000u || (bLow & 0x7fffffffu) > 0x7f800000u) { return false; }
  let firstHigh = getTimeLaneOrderKey(aHigh);
  let secondHigh = getTimeLaneOrderKey(bHigh);
  return firstHigh > secondHigh || (firstHigh == secondHigh && getTimeLaneOrderKey(aLow) >= getTimeLaneOrderKey(bLow));
}`;

/** Properties for {@link getTimeWindowClassifyNodes}. @internal */
export type TimeWindowClassifyProps = {
  id: string;
  /** Float32 rows, or exact Int64 word rows (`uint32x2`). */
  timestamps: Float32Rows | GPUInt64TimeWordRows;
  /** Float32 mode only. */
  timestampsLow?: Float32Rows;
  /** Same format as `timestamps`. */
  endTimestamps?: Float32Rows | GPUInt64TimeWordRows;
  /** Float32 mode only. */
  endTimestampsLow?: Float32Rows;
  /** Float32 window in float mode, packed `uint32` word window in word mode. */
  window: GraphDataView<'float32'> | GraphDataView<'uint32'>;
  mask: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
  fadeWeights?: Float32Rows;
  clipFractions?: GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>;
};

/**
 * Builds one classify node per nonempty timestamp chunk.
 *
 * Every per-row view shares the topology of `timestamps`. A kernel binds at most 8 storage
 * buffers, which is the WebGPU default `maxStorageBuffersPerShaderStage`.
 *
 * @internal
 */
export function getTimeWindowClassifyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TimeWindowClassifyProps
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const isWordMode = props.timestamps.format === 'uint32x2';
  validateTimeWindowClassifyMode(props, isWordMode);
  const isVector = isGraphVectorView(props.timestamps);
  const chunks = getGraphViewChunks(props.timestamps);
  const getChunk = <View extends GraphDataView | GraphVectorView>(
    view: View | undefined,
    chunkIndex: number
  ): GraphDataView | undefined =>
    view ? getGraphViewChunks(view as GraphDataView | GraphVectorView)[chunkIndex] : undefined;

  for (const [chunkIndex, chunk] of chunks.entries()) {
    if (chunk.length === 0) {
      continue;
    }
    const startLow = getChunk(props.timestampsLow, chunkIndex);
    const endHigh = getChunk(props.endTimestamps, chunkIndex);
    const endLow = getChunk(props.endTimestampsLow, chunkIndex);
    const weights = getChunk(props.fadeWeights, chunkIndex);
    const clip = getChunk(props.clipFractions, chunkIndex);
    if (isWordMode) {
      nodes.push(createWordClassifyNode(graph, props, chunkIndex, isVector, chunk, getChunk));
      continue;
    }
    const bindings: WGSLKernelBinding[] = [
      {name: 'params', view: props.window, type: 'u32', access: 'read'},
      {name: 'startHigh', view: chunk, type: 'u32', access: 'read'}
    ];
    if (startLow)
      bindings.push({
        name: 'startLow',
        view: startLow,
        type: 'u32',
        access: 'read'
      });
    if (endHigh)
      bindings.push({
        name: 'endHigh',
        view: endHigh,
        type: 'u32',
        access: 'read'
      });
    if (endLow)
      bindings.push({
        name: 'endLow',
        view: endLow,
        type: 'u32',
        access: 'read'
      });
    bindings.push({
      name: 'outputMask',
      view: getChunk(props.mask, chunkIndex) as GraphDataView,
      type: 'u32',
      access: 'read_write'
    });
    if (weights) {
      bindings.push({
        name: 'outputWeights',
        view: weights,
        type: 'f32',
        access: 'read_write'
      });
    }
    if (clip)
      bindings.push({
        name: 'outputClip',
        view: clip,
        type: 'f32',
        access: 'read_write'
      });

    const rowEndLow = endLow
      ? 'bitcast<f32>(endLow[endLowOffset + index])'
      : endHigh
        ? '0.0'
        : 'rowStartLow';
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: isVector ? `${props.id}-chunk-${chunkIndex}` : props.id,
        operation: 'GPUTimeWindowFilter',
        variant: 'classify',
        bindings,
        invocationCount: chunk.length,
        declarations: /* wgsl */ `
// Double-single difference (aHigh + aLow) - (bHigh + bLow). High parts are subtracted first so
// nearby large epoch values cancel exactly before the small low parts are added. The result is
// used for fade and clip ratios, where rounding is harmless.
fn timeDifference(aHigh: f32, aLow: f32, bHigh: f32, bLow: f32) -> f32 {
  return (aHigh - bHigh) + (aLow - bLow);
}

${FLOAT_TIME_BITS_AT_LEAST_WGSL}`,
        body: /* wgsl */ `
  let windowStartHighBits = params[paramsOffset + 0u];
  let windowStartHigh = bitcast<f32>(windowStartHighBits);
  let windowStartLowBits = params[paramsOffset + 1u];
  let windowStartLow = bitcast<f32>(windowStartLowBits);
  let windowEndHighBits = params[paramsOffset + 2u];
  let windowEndHigh = bitcast<f32>(windowEndHighBits);
  let windowEndLowBits = params[paramsOffset + 3u];
  let windowEndLow = bitcast<f32>(windowEndLowBits);
  let startFade = bitcast<f32>(params[paramsOffset + 4u]);
  let endFade = bitcast<f32>(params[paramsOffset + 5u]);

  let rowStartHighBits = startHigh[startHighOffset + index];
  let rowStartHigh = bitcast<f32>(rowStartHighBits);
  let rowStartLowBits = ${startLow ? 'startLow[startLowOffset + index]' : '0u'};
  let rowStartLow = bitcast<f32>(rowStartLowBits);
  let rowEndHighBits = ${endHigh ? 'endHigh[endHighOffset + index]' : 'rowStartHighBits'};
  let rowEndLowBits = ${endLow ? 'endLow[endLowOffset + index]' : endHigh ? '0u' : 'rowStartLowBits'};
  let rowEndHigh = bitcast<f32>(rowEndHighBits);
  let rowEndLow = ${rowEndLow};

  // Ordered comparisons are false for NaN, so NaN rows are rejected. A reversed window
  // (end < start) accepts nothing, interval rows included (B-13).
  let endAfterWindowStart = timeDifference(rowEndHigh, rowEndLow, windowStartHigh, windowStartLow);
  let startBeforeWindowEnd = timeDifference(windowEndHigh, windowEndLow, rowStartHigh, rowStartLow);
  let accepted =
    isTimeBitsAtLeast(windowEndHighBits, windowEndLowBits, windowStartHighBits, windowStartLowBits) &&
    isTimeBitsAtLeast(rowEndHighBits, rowEndLowBits, windowStartHighBits, windowStartLowBits) &&
    isTimeBitsAtLeast(windowEndHighBits, windowEndLowBits, rowStartHighBits, rowStartLowBits);
  outputMask[outputMaskOffset + index] = select(0u, 1u, accepted);
  ${
    weights
      ? `var startRamp = 1.0;
  if (startFade > 0.0) { startRamp = clamp(endAfterWindowStart / startFade, 0.0, 1.0); }
  var endRamp = 1.0;
  if (endFade > 0.0) { endRamp = clamp(startBeforeWindowEnd / endFade, 0.0, 1.0); }
  outputWeights[outputWeightsOffset + index] = select(0.0, min(startRamp, endRamp), accepted);`
      : ''
  }
  ${
    clip
      ? `let duration = timeDifference(rowEndHigh, rowEndLow, rowStartHigh, rowStartLow);
  var clipStart = 0.0;
  var clipEnd = 1.0;
  if (duration > 0.0) {
    clipStart = clamp(timeDifference(windowStartHigh, windowStartLow, rowStartHigh, rowStartLow) / duration, 0.0, 1.0);
    clipEnd = clamp(startBeforeWindowEnd / duration, 0.0, 1.0);
  }
  outputClip[outputClipOffset + 2u * index] = select(0.0, clipStart, accepted);
  outputClip[outputClipOffset + 2u * index + 1u] = select(0.0, clipEnd, accepted);`
      : ''
  }`
      })
    );
  }
  return nodes;
}

function validateTimeWindowClassifyMode(props: TimeWindowClassifyProps, isWordMode: boolean): void {
  const {id} = props;
  if (props.endTimestamps && (props.endTimestamps.format === 'uint32x2') !== isWordMode) {
    throw new Error(`${id} endTimestamps must have the same format as timestamps`);
  }
  if (isWordMode) {
    if (props.timestampsLow || props.endTimestampsLow) {
      throw new Error(`${id} timestampsLow and endTimestampsLow require float32 timestamps`);
    }
    if (props.window.format !== 'uint32') {
      throw new Error(`${id} uint32x2 word timestamps require a packed uint32 word window`);
    }
    if (props.window.length < GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH) {
      throw new Error(
        `${id} word window must hold ${GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH} uint32 values`
      );
    }
  } else {
    if (props.window.format !== 'float32') {
      throw new Error(`${id} float32 timestamps require a float32 window`);
    }
    if (props.window.length < GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH) {
      throw new Error(
        `${id} window must hold ${GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH} float32 values`
      );
    }
  }
}

/** Classify kernel for exact Int64 word timestamps. Storage bindings: at most 6. */
function createWordClassifyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TimeWindowClassifyProps,
  chunkIndex: number,
  isVector: boolean,
  chunk: GraphDataView,
  getChunk: (
    view: GraphDataView | GraphVectorView | undefined,
    chunkIndex: number
  ) => GraphDataView | undefined
): GPUCommandNode<Parameters> {
  const endWords = getChunk(props.endTimestamps, chunkIndex);
  const weights = getChunk(props.fadeWeights, chunkIndex);
  const clip = getChunk(props.clipFractions, chunkIndex);
  const bindings: WGSLKernelBinding[] = [
    {name: 'params', view: props.window, type: 'u32', access: 'read'},
    {name: 'startWords', view: chunk, type: 'u32', access: 'read'}
  ];
  if (endWords)
    bindings.push({
      name: 'endWords',
      view: endWords,
      type: 'u32',
      access: 'read'
    });
  bindings.push({
    name: 'outputMask',
    view: getChunk(props.mask, chunkIndex) as GraphDataView,
    type: 'u32',
    access: 'read_write'
  });
  if (weights) {
    bindings.push({
      name: 'outputWeights',
      view: weights,
      type: 'f32',
      access: 'read_write'
    });
  }
  if (clip)
    bindings.push({
      name: 'outputClip',
      view: clip,
      type: 'f32',
      access: 'read_write'
    });

  return createWGSLKernelNode<Parameters>(graph, {
    id: isVector ? `${props.id}-chunk-${chunkIndex}` : props.id,
    operation: 'GPUTimeWindowFilter',
    variant: 'classify-words',
    bindings,
    invocationCount: chunk.length,
    declarations: TIME_WORDS_WGSL,
    body: /* wgsl */ `
  let windowStart = vec2<u32>(params[paramsOffset + 0u], params[paramsOffset + 1u]);
  let windowEnd = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let windowStartFraction = bitcast<f32>(params[paramsOffset + 4u]);
  let windowEndFraction = bitcast<f32>(params[paramsOffset + 5u]);
  let startFade = bitcast<f32>(params[paramsOffset + 6u]);
  let endFade = bitcast<f32>(params[paramsOffset + 7u]);

  let rowStart = vec2<u32>(
    startWords[startWordsOffset + 2u * index],
    startWords[startWordsOffset + 2u * index + 1u]
  );
  ${
    endWords
      ? `let rowEnd = vec2<u32>(
    endWords[endWordsOffset + 2u * index],
    endWords[endWordsOffset + 2u * index + 1u]
  );`
      : 'let rowEnd = rowStart;'
  }

  let endAfterWindowStart = timeWordsDifference(rowEnd, 0.0, windowStart, windowStartFraction);
  let startBeforeWindowEnd = timeWordsDifference(windowEnd, windowEndFraction, rowStart, 0.0);
  // A reversed window (end < start) accepts nothing, interval rows included (B-13).
  let accepted =
    isTimeWordsAtLeast(windowEnd, windowEndFraction, windowStart, windowStartFraction) &&
    isTimeWordsAtLeast(rowEnd, 0.0, windowStart, windowStartFraction) &&
    isTimeWordsAtLeast(windowEnd, windowEndFraction, rowStart, 0.0);
  outputMask[outputMaskOffset + index] = select(0u, 1u, accepted);
  ${
    weights
      ? `var startRamp = 1.0;
  if (startFade > 0.0) { startRamp = clamp(endAfterWindowStart / startFade, 0.0, 1.0); }
  var endRamp = 1.0;
  if (endFade > 0.0) { endRamp = clamp(startBeforeWindowEnd / endFade, 0.0, 1.0); }
  outputWeights[outputWeightsOffset + index] = select(0.0, min(startRamp, endRamp), accepted);`
      : ''
  }
  ${
    clip
      ? `let duration = timeWordsDifference(rowEnd, 0.0, rowStart, 0.0);
  var clipStart = 0.0;
  var clipEnd = 1.0;
  if (duration > 0.0) {
    clipStart = clamp(timeWordsDifference(windowStart, windowStartFraction, rowStart, 0.0) / duration, 0.0, 1.0);
    clipEnd = clamp(startBeforeWindowEnd / duration, 0.0, 1.0);
  }
  outputClip[outputClipOffset + 2u * index] = select(0.0, clipStart, accepted);
  outputClip[outputClipOffset + 2u * index + 1u] = select(0.0, clipEnd, accepted);`
      : ''
  }`
  });
}
