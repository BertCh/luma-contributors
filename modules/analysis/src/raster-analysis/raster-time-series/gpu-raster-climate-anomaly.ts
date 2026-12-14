// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  createRasterTimeSeriesKernelNode,
  planRasterTimeSeriesChunks,
  validateRasterTimeSeriesBindings,
  validateRasterTimeSeriesViews,
  type RasterTimeSeriesField,
  type RasterTimeSeriesScalarView
} from './raster-time-series-chunks';
import {
  validateGraphPorts,
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {
  MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT,
  MAXIMUM_RASTER_STREAM_SLOT_COUNT,
  GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH
} from './gpu-raster-streaming-accumulator';
import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {getRasterFixedPointStateWGSL} from './raster-fixed-point-state-wgsl';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {RASTER_CLIMATE_RESIDUAL_WGSL} from './raster-climate-residual-wgsl';
import {
  captureGPURasterIrregularDateAxis,
  resolveGPURasterIrregularDateAxis,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';
import {
  captureGPURasterDateSlots,
  createGPURasterDateSlotNode,
  type GPURasterDateSlots
} from './raster-date-slots';

/** Properties of {@link GPURasterClimateAnomaly}. */
export type GPURasterClimateAnomalyProps<
  Rows extends GraphDataView<'uint32'> | GraphVectorView<'uint32'> = GraphDataView<'uint32'>
> = {
  id?: string;
  cellCount: number;
  slotCount: number;
  /** State from a {@link GPURasterStreamingAccumulator}; `moments` is needed for `output.standardDeviation` or a standardized anomaly. */
  state: {
    counts: Rows;
    sums: RasterTimeSeriesField<'uint32', Rows>;
    moments?: RasterTimeSeriesField<'uint32', Rows>;
    /** Optional sticky accumulator loss certificate, one word per cell/slot. Nonzero suppresses every statistic and anomaly for that slot. */
    status?: RasterTimeSeriesField<'uint32', Rows>;
  };
  /** The accumulator's parameters view, which holds the fixed-point unit exponents of `state`. */
  accumulatorParameters: GraphDataView<'float32'>;
  /** Slices of the optional anomaly chunk, in `[1, 256]`; required with `anomaly`. */
  chunkSliceCount?: number;
  /** Chunk to express as anomalies, cell-major; required with `output.anomaly`. */
  values?: RasterTimeSeriesField<'float32', Rows>;
  /** Slot of each chunk slice, with `output.anomaly` and without dateAxis. */
  slotIndices?: GraphDataView<'uint32'>;
  /** Dates of the optional anomaly chunk. Supply dateSlots instead of per-slice slotIndices. */
  dateAxis?: GPURasterIrregularDateAxis;
  /** The calendar table used to interpret the accumulated slots. Unmapped dates give NaN. */
  dateSlots?: GPURasterDateSlots;
  /** Divide anomalies by the slot standard deviation (`ddof = 1`). Needs `state.moments`. Defaults to false. */
  standardized?: boolean;
  output: {
    /** Mean per `cell * slotCount + slot`; NaN when the slot has no observations. */
    climatologyMean?: RasterTimeSeriesField<'float32', Rows>;
    /** Sample standard deviation per slot (`ddof = 1`); NaN with fewer than two observations. Needs `state.moments`. */
    standardDeviation?: RasterTimeSeriesField<'float32', Rows>;
    /** `value - mean` (or z-score) per `cell * chunkSliceCount + slice`; NaN for missing input or an empty slot. */
    anomaly?: RasterTimeSeriesField<'float32', Rows>;
  };
};

/**
 * Reads the climatology held in a raster streaming accumulator state: per-slot means
 * and sample standard deviations, and the anomaly of a chunk of slices against them. The state is
 * unchanged, so the climatology can serve any number of chunks.
 * Means divide in integer encoding units before rounding to float32. Residuals center in integer
 * units before float conversion. Standardized results divide scaled residuals and deviations, so
 * their physical intermediates need not fit float32. Supplied
 * state.status loss certificates suppress affected means, deviations and anomalies with NaN.
 *
 * Cell-major fields accept packed views or matching vector chunks of complete cell records.
 * Shared date, model and parameter tables remain packed.
 *
 * Per-frame: the view contents. Compile-time: `cellCount`, `slotCount`, `chunkSliceCount`,
 * `standardized`, date context, date-slot table shape, and which optional views exist.
 */
export class GPURasterClimateAnomaly<
  Rows extends GraphDataView<'uint32'> | GraphVectorView<'uint32'> = GraphDataView<'uint32'>
> implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunkProps: readonly GPURasterClimateAnomalyProps<Rows>[];
  constructor(readonly props: GPURasterClimateAnomalyProps<Rows>) {
    const captured = captureConstructionFields(props, [
      'id',
      'cellCount',
      'slotCount',
      'state',
      'accumulatorParameters',
      'chunkSliceCount',
      'values',
      'slotIndices',
      'dateAxis',
      'dateSlots',
      'standardized',
      'output'
    ]);
    const id = captured.id ?? 'raster-climate-anomaly';
    const dateAxis =
      captured.dateAxis === undefined
        ? undefined
        : captureGPURasterIrregularDateAxis(id, captured.dateAxis);
    const dateSlots =
      captured.dateSlots === undefined
        ? undefined
        : captureGPURasterDateSlots(id, captured.dateSlots);
    const snapshot = Object.freeze({
      ...captured,
      dateAxis,
      dateSlots,
      state: captureConstructionFields(captured.state, ['counts', 'sums', 'moments', 'status']),
      output:
        captured.output &&
        captureConstructionFields(captured.output, [
          'climatologyMean',
          'standardDeviation',
          'anomaly'
        ])
    });
    this.props = snapshot;
    validateRequirement(
      snapshot.id ?? 'raster-climate-anomaly',
      snapshot.output !== null && typeof snapshot.output === 'object',
      `output must be a required map; received ${snapshot.output}`
    );
    validateGraphPorts(snapshot.id ?? 'raster-climate-anomaly', snapshot, {
      'state.counts': {required: true, viewType: 'either', formats: ['uint32']},
      'state.sums': {required: true, viewType: 'either', formats: ['uint32']},
      'state.moments': {required: false, viewType: 'either', formats: ['uint32']},
      'state.status': {required: false, viewType: 'either', formats: ['uint32']},
      accumulatorParameters: {required: true, viewType: 'data', formats: ['float32']},
      values: {required: false, viewType: 'either', formats: ['float32']},
      slotIndices: {required: false, viewType: 'data', formats: ['uint32']},
      'output.climatologyMean': {required: false, viewType: 'either', formats: ['float32']},
      'output.standardDeviation': {required: false, viewType: 'either', formats: ['float32']},
      'output.anomaly': {required: false, viewType: 'either', formats: ['float32']}
    });
    this.id = id;
    const {cellCount, slotCount, state, output, standardized} = snapshot;
    validateCapacity(id, 'cellCount', cellCount);
    validateCapacity(id, 'slotCount', slotCount, 1, MAXIMUM_RASTER_STREAM_SLOT_COUNT);
    validateCapacity(id, 'cellCount times slotCount', cellCount * slotCount);
    validateRequirement(
      id,
      snapshot.accumulatorParameters.length >= GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH,
      `accumulatorParameters must hold ${GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH} entries`
    );
    validateRequirement(
      id,
      !!(output.climatologyMean || output.standardDeviation || output.anomaly),
      'output needs at least one of climatologyMean, standardDeviation or anomaly'
    );
    validateRequirement(
      id,
      !!dateAxis === !!dateSlots && (!dateAxis || snapshot.slotIndices === undefined),
      'dateAxis and dateSlots must be supplied together and exclude slotIndices'
    );
    validateRequirement(id, !dateAxis || !!output.anomaly, 'dateAxis requires output.anomaly');
    const entries = cellCount * slotCount;
    validateRequirement(
      id,
      !state.status || state.status.length >= entries,
      `state.status must hold at least cellCount times slotCount (${entries}) entries; received ${state.status?.length}`
    );
    validateRequirement(
      id,
      state.counts.length >= entries && state.sums.length >= entries * 3,
      'state.counts and state.sums must hold cellCount times slotCount entries (sums three times that)'
    );
    validateRequirement(
      id,
      !(output.standardDeviation || standardized) ||
        (!!state.moments && state.moments.length >= entries * 3),
      'state.moments with three entries per slot is required for standardDeviation or standardized anomalies'
    );
    validateRequirement(
      id,
      (!output.climatologyMean || output.climatologyMean.length >= entries) &&
        (!output.standardDeviation || output.standardDeviation.length >= entries),
      'output.climatologyMean and output.standardDeviation must hold cellCount times slotCount entries'
    );
    if (output.anomaly) {
      const chunk = snapshot.chunkSliceCount ?? 0;
      validateCapacity(id, 'chunkSliceCount', chunk, 1, MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT);
      if (dateAxis) resolveGPURasterIrregularDateAxis(id, dateAxis, chunk);
      validateRequirement(
        id,
        !!snapshot.values &&
          snapshot.values.length >= cellCount * chunk &&
          (!!dateSlots || (!!snapshot.slotIndices && snapshot.slotIndices.length >= chunk)) &&
          output.anomaly.length >= cellCount * chunk,
        'output.anomaly requires values per cell and slice, and slotIndices or dateAxis per slice'
      );
    }
    this.chunkProps = planRasterTimeSeriesChunks(id, snapshot, {
      'state.counts': snapshot.slotCount,
      'state.sums': snapshot.slotCount * 3,
      'state.moments': snapshot.slotCount * 3,
      'state.status': snapshot.slotCount,
      values: snapshot.chunkSliceCount ?? 1,
      'output.climatologyMean': snapshot.slotCount,
      'output.standardDeviation': snapshot.slotCount,
      'output.anomaly': snapshot.chunkSliceCount ?? 1
    });
    this.estimatedCommandNodeCount =
      this.chunkProps.length *
        ((snapshot.output.climatologyMean || snapshot.output.standardDeviation ? 1 : 0) +
          (snapshot.output.anomaly ? 1 : 0)) +
      Number(Boolean(dateSlots));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (dateAxis && dateSlots) {
      const dateInputs = [dateAxis.acquisitionTimes, dateSlots.boundaries, dateSlots.slotIndices];
      const stateInputs = this.getStateInputs();
      const queryInputs = snapshot.values ? [...stateInputs, snapshot.values] : stateInputs;
      validateRasterTimeSeriesViews(id, [...dateInputs, ...queryInputs], this.getOutputs(), [
        {inputs: dateInputs, outputs: []},
        {
          inputs: stateInputs,
          outputs: [
            ...(output.climatologyMean ? [output.climatologyMean] : []),
            ...(output.standardDeviation ? [output.standardDeviation] : [])
          ]
        },
        {inputs: queryInputs, outputs: output.anomaly ? [output.anomaly] : []}
      ]);
    } else {
      validateRasterTimeSeriesViews(id, this.getInputs(), this.getOutputs());
    }
  }

  private getStateInputs(): RasterTimeSeriesScalarView[] {
    const {state, accumulatorParameters} = this.props;
    return [
      accumulatorParameters,
      state.counts,
      state.sums,
      ...(state.moments ? [state.moments] : []),
      ...(state.status ? [state.status] : [])
    ];
  }

  private getInputs(): RasterTimeSeriesScalarView[] {
    const {values, slotIndices, dateAxis, dateSlots} = this.props;
    return [
      ...this.getStateInputs(),
      ...(values ? [values] : []),
      ...(slotIndices ? [slotIndices] : []),
      ...(dateAxis && dateSlots
        ? [dateAxis.acquisitionTimes, dateSlots.boundaries, dateSlots.slotIndices]
        : [])
    ];
  }

  private getOutputs(): RasterTimeSeriesScalarView[] {
    const {climatologyMean, standardDeviation, anomaly} = this.props.output;
    return [
      ...(climatologyMean ? [climatologyMean] : []),
      ...(standardDeviation ? [standardDeviation] : []),
      ...(anomaly ? [anomaly] : [])
    ];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRasterTimeSeriesBindings(graph, this.id, [...this.getInputs(), ...this.getOutputs()]);
    const {dateAxis, dateSlots, chunkSliceCount} = this.props;
    const calendar =
      dateAxis && dateSlots && chunkSliceCount !== undefined
        ? createGPURasterDateSlotNode(
            graph,
            this.id,
            'GPURasterClimateAnomaly',
            chunkSliceCount,
            dateAxis,
            dateSlots
          )
        : undefined;
    const chunkNodes = this.chunkProps.flatMap((props, chunkIndex) =>
      this.getChunkCommandNodes(graph, {
        ...props,
        slotIndices: calendar?.sliceSlots ?? props.slotIndices,
        id: `${this.id}-chunk-${chunkIndex}`
      } as unknown as GPURasterClimateAnomalyProps)
    );
    return calendar ? [calendar.node, ...chunkNodes] : chunkNodes;
  }

  private getChunkCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPURasterClimateAnomalyProps
  ): readonly GPUCommandNode<Parameters>[] {
    const id = props.id!;
    const {cellCount, slotCount, state, output, values, slotIndices} = props;
    const nodes: GPUCommandNode<Parameters>[] = [];
    const stateBindings = [
      rasterBinding('accumulatorParameters', props.accumulatorParameters),
      rasterBinding('counts', state.counts),
      rasterBinding('sums', state.sums),
      ...(state.moments ? [rasterBinding('moments', state.moments)] : []),
      ...(state.status ? [rasterBinding('stateStatus', state.status)] : [])
    ];
    const statisticsDeclarations = `${RASTER_FINITE_WGSL}
${FIXED_POINT_WGSL}
${RASTER_CLIMATE_RESIDUAL_WGSL}
${getRasterFixedPointStateWGSL('sums', false)}
${state.moments ? getRasterFixedPointStateWGSL('moments', false) : ''}
fn slotMean(entry: u32) -> f32 {
  ${state.status ? 'if (stateStatus[stateStatusOffset + entry] != 0u) { return missing(); }' : ''}
  let count = counts[countsOffset + entry];
  if (count == 0u) { return missing(); }
  let sumUnit = i32(accumulatorParameters[accumulatorParametersOffset + 2u]);
  return climateMean(loadSums(entry), count, sumUnit);
}
${
  state.moments
    ? `fn slotDeviationScale(entry: u32) -> vec2<f32> {
  ${state.status ? 'if (stateStatus[stateStatusOffset + entry] != 0u) { return vec2<f32>(missing(), 0.0); }' : ''}
  let count = counts[countsOffset + entry];
  if (count < 2u) { return vec2<f32>(missing(), 0.0); }
  let momentUnit = i32(accumulatorParameters[accumulatorParametersOffset + 3u]);
  let halfExponent = momentUnit / 2;
  let scaledMoment = getFixedPointFloat(loadMoments(entry), momentUnit - 2 * halfExponent);
  return vec2<f32>(sqrt(max(scaledMoment / f32(count - 1u), 0.0)), f32(halfExponent));
}
fn slotStandardDeviation(entry: u32) -> f32 {
  let deviationScale = slotDeviationScale(entry);
  return climateScale(deviationScale.x, i32(deviationScale.y));
}`
    : ''
}
${
  output.anomaly
    ? `fn slotDifference(entry: u32, queryValue: f32) -> vec2<f32> {
  ${state.status ? 'if (stateStatus[stateStatusOffset + entry] != 0u) { return vec2<f32>(missing(), 0.0); }' : ''}
  let count = counts[countsOffset + entry];
  if (count == 0u) { return vec2<f32>(missing(), 0.0); }
  return climateResidual(loadSums(entry), count, queryValue,
    i32(accumulatorParameters[accumulatorParametersOffset + 2u]));
}`
    : ''
}`;
    if (output.climatologyMean || output.standardDeviation) {
      nodes.push(
        createRasterTimeSeriesKernelNode<Parameters>(graph, {
          id: `${id}-climatology`,
          operation: 'GPURasterClimateAnomaly',
          variant: 'climatology',
          invocationCount: cellCount * slotCount,
          workgroupSize: 64,
          bindings: [
            ...stateBindings,
            ...(output.climatologyMean
              ? [rasterBinding('climatologyMean', output.climatologyMean, true)]
              : []),
            ...(output.standardDeviation
              ? [rasterBinding('standardDeviation', output.standardDeviation, true)]
              : [])
          ],
          declarations: statisticsDeclarations,
          body: `${output.climatologyMean ? 'climatologyMean[climatologyMeanOffset + index] = slotMean(index);' : ''}
${output.standardDeviation ? 'standardDeviation[standardDeviationOffset + index] = slotStandardDeviation(index);' : ''}`
        })
      );
    }
    if (output.anomaly) {
      const chunk = props.chunkSliceCount!;
      nodes.push(
        createRasterTimeSeriesKernelNode<Parameters>(graph, {
          id: `${id}-anomaly`,
          operation: 'GPURasterClimateAnomaly',
          variant: 'anomaly',
          invocationCount: cellCount * chunk,
          workgroupSize: 64,
          bindings: [
            ...stateBindings,
            rasterBinding('values', values!),
            rasterBinding('slotIndices', slotIndices!),
            rasterBinding('anomalyOut', output.anomaly, true)
          ],
          declarations: statisticsDeclarations,
          body: `let cell = index / ${chunk}u;
let slice = index % ${chunk}u;
let value = values[valuesOffset + index];
let slot = slotIndices[slotIndicesOffset + slice];
var result = missing();
if (finite(value) && slot < ${slotCount}u) {
  let entry = cell * ${slotCount}u + slot;
  let difference = slotDifference(entry, value);
  ${
    props.standardized
      ? `let deviation = slotDeviationScale(entry);
  if (deviation.x > 0.0) { result = climateScale(difference.x / deviation.x, i32(difference.y - deviation.y)); }`
      : 'result = climateScale(difference.x, i32(difference.y));'
  }
}
anomalyOut[anomalyOutOffset + index] = result;`
        })
      );
    }
    return nodes;
  }
}
