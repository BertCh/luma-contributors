// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  createRasterTimeSeriesNodes,
  planRasterTimeSeriesChunks,
  rasterTimeSeriesBinding as rasterBinding,
  validateRasterTimeSeriesViews as validateRasterViews,
  validateRasterTimeSeriesGraph as validateRasterGraph,
  type RasterTimeSeriesScalarView as RasterScalarView,
  type RasterTimeSeriesView,
  type RasterTimeSeriesChunkPlan
} from './raster-time-series-chunks-b';
import {
  validateCapacity,
  validateGraphPorts,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  FIXED_POINT_WGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {FINITE_MEAN_WGSL} from '../../dataframe-analysis/key-join/finite-mean-wgsl';
import {splitTimeWords} from '../../dataframe-analysis/time-window-filter/time-words';
import {
  MAXIMUM_RASTER_DATE_OFFSET,
  RASTER_DATE_AXIS_WORDS_WGSL,
  captureGPURasterIrregularDateAxis,
  getGPURasterDateAxisBinding,
  resolveGPURasterIrregularDateAxis,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';
import {
  GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH,
  MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT
} from './gpu-raster-streaming-accumulator';
import {
  validateRasterStreamFrame,
  type GPURasterStreamFrameSettings
} from './raster-stream-parameters';

/** Window length: each output sample rescans the window on the thread, so it is a per-thread bound. */
export const MAXIMUM_ROLLING_WINDOW_LENGTH = 128;

/** Dated parameter layout: reset, active slice count, duration low word, duration high word. */
export const GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH = 4;

/** At capacity 128, the 96-bit sum has room for 24 sample bits and this exponent span. */
const MAXIMUM_ROLLING_EXPONENT_SPAN = 63;

/** Packs the dated rolling controls into a uint32 parameter view. */
export function getGPURasterRollingMeanDateParameterValues(
  settings: GPURasterStreamFrameSettings & {windowDuration: bigint},
  chunkSliceCount: number,
  destination: Uint32Array = new Uint32Array(GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH)
): Uint32Array {
  const id = 'getGPURasterRollingMeanDateParameterValues';
  const {reset, windowDuration} = settings;
  const activeSliceCount = settings.activeSliceCount ?? chunkSliceCount;
  validateRasterStreamFrame(
    id,
    chunkSliceCount,
    activeSliceCount,
    MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT
  );
  validateRequirement(id, typeof reset === 'boolean', 'reset must be boolean');
  validateRequirement(
    id,
    typeof windowDuration === 'bigint' &&
      windowDuration >= 1n &&
      windowDuration <= MAXIMUM_RASTER_DATE_OFFSET,
    'windowDuration must be a bigint in [1, 2^63 - 1] ticks'
  );
  validateRequirement(
    id,
    destination.length >= GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH} uint32 words`
  );
  const {low, high} = splitTimeWords(windowDuration);
  destination.set([reset ? 1 : 0, activeSliceCount, low, high]);
  return destination;
}

/** Properties of {@link GPURasterRollingMean}. */
export type GPURasterRollingMeanProps<Rows extends RasterScalarView = GraphDataView> = {
  id?: string;
  cellCount: number;
  /** Slices of each chunk, in `[1, 256]`. */
  chunkSliceCount: number;
  /** Trailing window in slices, or ring capacity with dateAxis, in `[1, 128]`. */
  windowLength: number;
  /** Accumulation for regular windows. Defaults to 'float32'. Omit when using dateAxis. */
  regularAccumulation?: 'float32' | 'fixed-point';
  /** Strictly increasing dates, including across successive active chunks between resets. */
  dateAxis?: GPURasterIrregularDateAxis;
  /** Required with dateAxis. Caller-owned low/high uint32 words for each entry of ring. */
  timeRing?: RasterTimeSeriesView<'uint32', Rows>;
  /** Cell-major chunk `cell * chunkSliceCount + slice`; nonfinite samples are missing. */
  values: RasterTimeSeriesView<'float32', Rows>;
  /** Per-observation QA; zero makes the sample missing. */
  mask?: RasterTimeSeriesView<'uint32', Rows>;
  /** Dated uint32 controls or regular float32 streaming controls, as selected by dateAxis. */
  parameters: GraphDataView<'float32'> | GraphDataView<'uint32'>;
  /** Caller-owned ring of the last `windowLength` samples per cell (float32), carried between chunks. */
  ring: RasterTimeSeriesView<'float32', Rows>;
  /** Caller-owned samples seen so far per cell (uint32). */
  seenCount: RasterTimeSeriesView<'uint32', Rows>;
  /** Rolling mean per chunk slice, `cell * chunkSliceCount + slice`; NaN for incomplete windows. */
  output: RasterTimeSeriesView<'float32', Rows>;
};

/**
 * Trailing rolling mean over a chunked stream, the aggregation SPI and SPEI apply before fitting.
 * Any missing sample in the window makes that output missing, matching xclim's
 * `rolling(...).mean(skipna=False)`. The window state lives in caller-owned buffers between chunks.
 * Regular windows sum in float32 in ring order by default. With
 * `regularAccumulation: 'fixed-point'`, the signed 96-bit sum uses a unit derived from the largest
 * magnitude and window size. Every float32 sample is exact in that unit when the exponent span is
 * at most 63 (using the minimum normal exponent for subnormals). In wider windows each sample
 * can round by at most half a unit. The retained mean rounds once to float32.
 *
 * With `dateAxis`, average the observations in `(time - windowDuration, time]`. The stream
 * must reach the left edge, and the ring must cover all included observations. Warmup,
 * insufficient ring capacity, a missing observation, or saturated seenCount yield NaN.
 * Dated windows with an exponent span above 63 among nonzero values also yield NaN. Subnormal
 * values use the float32 minimum normal exponent for this check. A reset starts a new history.
 *
 * Per-frame: `parameters` and the contents of the views. Compile-time: `cellCount`,
 * `chunkSliceCount`, `windowLength`, `regularAccumulation`, date context and optional view layout.
 *
 * Cell-major views accept matching chunks of complete cell records; shared tables stay packed.
 */
export class GPURasterRollingMean<Rows extends RasterScalarView = GraphDataView>
  implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly props: GPURasterRollingMeanProps<Rows>;
  readonly chunkPlan: RasterTimeSeriesChunkPlan;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPURasterRollingMeanProps<Rows> & {values: Rows}) {
    const captured = captureConstructionFields(props, [
      'id',
      'cellCount',
      'chunkSliceCount',
      'windowLength',
      'regularAccumulation',
      'dateAxis',
      'timeRing',
      'values',
      'mask',
      'parameters',
      'ring',
      'seenCount',
      'output'
    ]);
    const id = captured.id ?? 'raster-rolling-mean';
    this.id = id;
    const {regularAccumulation} = captured;
    validateRequirement(
      id,
      regularAccumulation === undefined ||
        regularAccumulation === 'float32' ||
        regularAccumulation === 'fixed-point',
      "regularAccumulation must be 'float32' or 'fixed-point'"
    );
    validateRequirement(
      id,
      regularAccumulation === undefined || captured.dateAxis === undefined,
      'regularAccumulation must be omitted with dateAxis'
    );
    const dateAxis =
      captured.dateAxis === undefined
        ? undefined
        : captureGPURasterIrregularDateAxis(id, captured.dateAxis);
    props = Object.freeze({...captured, dateAxis});
    this.props = props;
    validateGraphPorts(id, props, {
      values: {required: true, viewType: 'either', formats: ['float32']},
      mask: {required: false, viewType: 'either', formats: ['uint32']},
      parameters: {required: true, viewType: 'data', formats: [dateAxis ? 'uint32' : 'float32']},
      ring: {required: true, viewType: 'either', formats: ['float32']},
      timeRing: {required: false, viewType: 'either', formats: ['uint32']},
      seenCount: {required: true, viewType: 'either', formats: ['uint32']},
      output: {required: true, viewType: 'either', formats: ['float32']}
    });
    validateCapacity(id, 'cellCount', props.cellCount);
    validateCapacity(
      id,
      'chunkSliceCount',
      props.chunkSliceCount,
      1,
      MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT
    );
    validateCapacity(id, 'windowLength', props.windowLength, 1, MAXIMUM_ROLLING_WINDOW_LENGTH);
    validateRequirement(
      id,
      dateAxis !== undefined || props.timeRing === undefined,
      'timeRing requires dateAxis'
    );
    if (dateAxis) {
      resolveGPURasterIrregularDateAxis(id, dateAxis, props.chunkSliceCount);
      const {timeRing} = props;
      const timeRingWordCount = 2 * props.cellCount * props.windowLength;
      validateCapacity(id, 'timeRing required word count', timeRingWordCount);
      validateRequirement(
        id,
        timeRing !== undefined && timeRing.length >= timeRingWordCount,
        'timeRing must hold two uint32 words per cell and ring entry'
      );
    }
    const observationCount = props.cellCount * props.chunkSliceCount;
    validateCapacity(id, 'cellCount times chunkSliceCount', observationCount);
    validateRequirement(
      id,
      props.values.length >= observationCount &&
        (!props.mask || props.mask.length >= observationCount) &&
        props.output.length >= observationCount,
      'values, mask and output must hold cellCount times chunkSliceCount entries'
    );
    validateRequirement(
      id,
      props.ring.length >= props.cellCount * props.windowLength &&
        props.seenCount.length >= props.cellCount,
      'ring must hold cellCount times windowLength entries and seenCount one entry per cell'
    );
    const parameterLength = dateAxis
      ? GPU_RASTER_ROLLING_MEAN_DATE_PARAMETER_LENGTH
      : GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH;
    validateRequirement(
      id,
      props.parameters.length >= parameterLength,
      `parameters must hold ${parameterLength} entries`
    );
    this.chunkPlan = planRasterTimeSeriesChunks(this.id, props.cellCount, {
      values: {view: props.values, entriesPerCell: props.chunkSliceCount},
      mask: {view: props.mask, entriesPerCell: props.chunkSliceCount},
      ring: {view: props.ring, entriesPerCell: props.windowLength},
      timeRing: {view: props.timeRing, entriesPerCell: 2 * props.windowLength},
      seenCount: {view: props.seenCount, entriesPerCell: 1},
      output: {view: props.output, entriesPerCell: props.chunkSliceCount}
    });
    this.estimatedCommandNodeCount = this.chunkPlan.estimatedCommandNodeCount;
    validateRasterViews(this.id, this.getInputs(), this.getOutputs(), this.chunkPlan);
  }

  private getInputs(): RasterScalarView[] {
    const {values, mask, parameters, dateAxis} = this.props;
    return [
      values,
      parameters,
      ...(mask ? [mask] : []),
      ...(dateAxis ? [dateAxis.acquisitionTimes] : [])
    ];
  }

  private getOutputs(): RasterScalarView[] {
    const {ring, seenCount, output, timeRing} = this.props;
    return [ring, seenCount, output, ...(timeRing ? [timeRing] : [])];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {
      chunkSliceCount: chunk,
      windowLength: window,
      values,
      mask,
      parameters,
      dateAxis,
      timeRing
    } = props;
    validateRasterGraph(id, graph, this.getInputs(), this.getOutputs());
    const useFixedPoint = props.regularAccumulation === 'fixed-point';
    const normalizationExponent = Math.ceil(Math.log2(window));
    return createRasterTimeSeriesNodes<Parameters>(graph, this.chunkPlan, {
      id,
      operation: 'GPURasterRollingMean',
      invocationCount: props.cellCount,
      workgroupSize: 64,
      bindings: [
        rasterBinding('values', values),
        rasterBinding('parameters', parameters),
        ...(mask ? [rasterBinding('mask', mask)] : []),
        ...(dateAxis ? [getGPURasterDateAxisBinding(dateAxis)] : []),
        ...(timeRing ? [rasterBinding('timeRing', timeRing, true)] : []),
        rasterBinding('ring', props.ring, true),
        rasterBinding('seenCount', props.seenCount, true),
        rasterBinding('rolling', props.output, true)
      ],
      declarations: dateAxis
        ? `${RASTER_FINITE_WGSL}
${FIXED_POINT_WGSL}
${RASTER_DATE_AXIS_WORDS_WGSL}
fn inTrailingWindow(date: vec2<u32>, ringEntry: u32, duration: vec2<u32>) -> bool {
  let word = timeRingOffset + 2u * ringEntry;
  let elapsed = timeWordsSubtract(date, vec2<u32>(timeRing[word], timeRing[word + 1u]));
  return elapsed.y < duration.y || (elapsed.y == duration.y && elapsed.x < duration.x);
}`
        : useFixedPoint
          ? `${RASTER_FINITE_WGSL}
${GET_NAN_WGSL}
${FIXED_POINT_WGSL}
${FINITE_MEAN_WGSL}`
          : RASTER_FINITE_WGSL,
      body: `var seen = seenCount[seenCountOffset + index];
${
  dateAxis
    ? `if (parameters[parametersOffset] != 0u) { seen = 0u; }
let activeSliceCount = min(parameters[parametersOffset + 1u], ${chunk}u);
let duration = vec2<u32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
let validDuration = any(duration != vec2<u32>(0u)) && !timeWordsIsNegative(duration);`
    : `if (parameters[parametersOffset] != 0.0) { seen = 0u; }
let activeSliceCount = u32(clamp(parameters[parametersOffset + 1u], 0.0, ${chunk}.0));`
}
for (var slice = 0u; slice < ${chunk}u; slice++) {
  if (slice >= activeSliceCount) { rolling[rollingOffset + index * ${chunk}u + slice] = missing(); continue; }
  let source = index * ${chunk}u + slice;
  var value = values[valuesOffset + source];
  if (!finite(value) ${mask ? '|| mask[maskOffset + source] == 0u' : ''}) { value = missing(); }
  ${
    dateAxis
      ? `
  if (seen == 0xffffffffu) { rolling[rollingOffset + source] = missing(); continue; }
  let date = rasterAxisWords(slice);
  let ringBase = index * ${window}u;
  let writeSlot = seen % ${window}u;
  let writeEntry = ringBase + writeSlot;
  var reachedBoundary = false;
  if (seen >= ${window}u) {
    // The displaced timestamp is the latest one outside the retained history.
    reachedBoundary = !inTrailingWindow(date, writeEntry, duration);
  }
  let word = timeRingOffset + 2u * writeEntry;
  timeRing[word] = date.x;
  timeRing[word + 1u] = date.y;
  ring[ringOffset + writeEntry] = value;
  seen++;
  var maximumBits = 0u;
  var minimumNonzeroBits = 0x7f7fffffu;
  var validCount = 0u;
  var complete = true;
  for (var age = 0u; age < ${window}u; age++) {
    if (age == seen) { break; }
    let entry = ringBase + (writeSlot + ${window}u - age) % ${window}u;
    if (!inTrailingWindow(date, entry, duration)) { reachedBoundary = true; break; }
    let observation = ring[ringOffset + entry];
    if (!finite(observation)) { complete = false; break; }
    let magnitudeBits = bitcast<u32>(observation) & 0x7fffffffu;
    maximumBits = max(maximumBits, magnitudeBits);
    if (magnitudeBits > 0u) { minimumNonzeroBits = min(minimumNonzeroBits, magnitudeBits); }
    validCount++;
  }
  var mean = missing();
  let magnitude = bitcast<f32>(maximumBits);
  let maximumExponent = getFixedPointExponentBits(magnitude);
  let minimumExponent = getFixedPointExponentBits(bitcast<f32>(minimumNonzeroBits));
  let supportedRange = maximumBits == 0u || maximumExponent <= minimumExponent + ${MAXIMUM_ROLLING_EXPONENT_SPAN}u;
  if (validDuration && reachedBoundary && complete && validCount > 0u && supportedRange) {
    let unitExponent = getFixedPointUnitExponent(maximumExponent, ${getFixedPointHeadroomBits(window)}u);
    var total = vec3<u32>(0u);
    for (var age = 0u; age < ${window}u; age++) {
      if (age == validCount) { break; }
      let entry = ringBase + (writeSlot + ${window}u - age) % ${window}u;
      total = addFixedPoint(total, quantizeFixedPoint(ring[ringOffset + entry], unitExponent));
    }
    // Rescale before float conversion, so a finite mean can survive a sum above float32 range.
    let scaled = getFixedPointFloat(total, unitExponent - ${normalizationExponent}i);
    mean = clamp(scaled * (${2 ** normalizationExponent}.0 / f32(validCount)), -magnitude, magnitude);
  }
  `
      : useFixedPoint
        ? `let ringBase = ringOffset + index * ${window}u;
  ring[ringBase + seen % ${window}u] = value;
  seen++;
  var mean = missing();
  if (seen >= ${window}u) {
    var maximumExponent = 0u;
    var complete = true;
    for (var entry = 0u; entry < ${window}u; entry++) {
      let observation = ring[ringBase + entry];
      if (!finite(observation)) { complete = false; break; }
      maximumExponent = max(maximumExponent, getFixedPointExponentBits(observation));
    }
    if (complete) {
      let unitExponent = getFixedPointUnitExponent(maximumExponent, ${getFixedPointHeadroomBits(window)}u);
      var total = vec3<u32>(0u);
      for (var entry = 0u; entry < ${window}u; entry++) {
        total = addFixedPoint(total, quantizeFixedPoint(ring[ringBase + entry], unitExponent));
      }
      mean = getFiniteFixedPointMean(total, unitExponent, ${window}u);
    }
  }`
        : `ring[ringOffset + index * ${window}u + seen % ${window}u] = value;
  seen++;
  var mean = missing();
  if (seen >= ${window}u) {
    var total = 0.0;
    var complete = true;
    for (var entry = 0u; entry < ${window}u; entry++) {
      let observation = ring[ringOffset + index * ${window}u + entry];
      if (!finite(observation)) { complete = false; break; }
      total += observation;
    }
    if (complete) { mean = total / ${window}.0; }
  }`
  }
  rolling[rollingOffset + index * ${chunk}u + slice] = mean;
}
seenCount[seenCountOffset + index] = seen;`
    });
  }
}
