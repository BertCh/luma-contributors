// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GraphDataView,
  GraphVectorView,
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer
} from '@luma.gl/graph/gpu-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphPorts,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  RASTER_FINITE_WGSL,
  getRasterLeastSquaresWGSL,
  rasterBinding
} from '../remote-sensing/raster-kernel-utils';
import {MAXIMUM_BFAST_MONITOR_SLICE_COUNT} from '../raster-time-series/gpu-raster-bfast-monitor';
import {getRasterHarmonicTrendDesignWGSL} from '../raster-time-series/raster-harmonic-trend-design-wgsl';
import {
  captureGPURasterIrregularDateAxis,
  getGPURasterDateAxisBinding,
  getGPURasterDateAxisDeclarations,
  resolveGPURasterIrregularDateAxis,
  type GPURasterIrregularDateAxis
} from '../raster-time-series/raster-irregular-date-axis';
import {
  createRasterTimeSeriesKernelNode,
  planRasterTimeSeriesChunks,
  validateRasterTimeSeriesBindings,
  validateRasterTimeSeriesViews,
  type RasterTimeSeriesField,
  type RasterTimeSeriesScalarView
} from '../raster-time-series/raster-time-series-chunks';
import {getRasterBFASTBreakpointsWGSL} from './bfast-breakpoints-kernel';

/** Bounds serial interval QR and keeps the worst-case declared private state within 8 KiB. */
export const MAXIMUM_BFAST_BREAKPOINT_HISTORY_SLICE_COUNT = 32;
/** Caps the number of per-cell dynamic-programming rows. */
export const MAXIMUM_BFAST_BREAKPOINT_COUNT = 4;
/** Caps each interval's harmonic design at eight columns with the intercept and trend. */
export const MAXIMUM_BFAST_BREAKPOINT_HARMONIC_COUNT = 3;

export type GPURasterBFASTBreakpointsOutput<
  Rows extends RasterTimeSeriesScalarView = GraphDataView<'float32'>
> = {
  /** One BIC-selected break count per cell. Zero when the fit is invalid. */
  breakCount: RasterTimeSeriesField<'uint32', Rows>;
  /**
   * One `maximumBreakCount` record per cell. Ascending zero-based input slice indices of the
   * first valid observation in each new segment. Unused entries are 0xffffffff.
   */
  breakSlices: RasterTimeSeriesField<'uint32', Rows>;
  /** One word per cell: 1 for a valid partition (including no break), 0 otherwise. */
  validity: RasterTimeSeriesField<'uint32', Rows>;
};

export type GPURasterBFASTBreakpointsProps<
  Rows extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> = {
  id?: string;
  cellCount: number;
  sliceCount: number;
  /** Cell-major input, `cell * sliceCount + slice`. Nonfinite values are missing. */
  values: Rows;
  /** Per-observation QA. Zero excludes the observation. */
  mask?: RasterTimeSeriesField<'uint32', Rows>;
  /** Packed float32 period in years at index zero. Accepts BFAST Monitor's parameter view. */
  parameters: GraphDataView<'float32'>;
  dateAxis: GPURasterIrregularDateAxis;
  /** Number of leading slices to search. Defaults to `sliceCount`. */
  historySliceCount?: number;
  /** Number of harmonics, from 0 to 3. Defaults to 1. */
  harmonicCount?: number;
  /** Include the linear trend column. Defaults to true. */
  includeTrend?: boolean;
  /** Minimum valid observations in each segment, at least one more than the column count. */
  minimumSegmentLength: number;
  /** Maximum number of breaks considered by BIC, from 1 to 4. */
  maximumBreakCount: number;
  output: GPURasterBFASTBreakpointsOutput<Rows>;
};

/**
 * Reference tier. Bai–Perron least-squares partitioning of a short per-cell history with
 * independent harmonic/trend coefficients in each regime and a shared residual variance.
 * QR fits every admissible interval. The dynamic programme finds the minimum sum of interval
 * RSS for each admissible break count. Gaussian BIC counts all coefficients, one parameter per
 * break, and the shared variance. A zero residual wins over any positive residual, and exact
 * fits prefer fewer breaks. Interval-cost ties
 * favor an earlier last break at each DP state. Dates and values beyond the history are unused.
 *
 * Per-frame: contents of values, mask, acquisitionTimes and parameters (period).
 * Compile-time: counts, model, minimumSegmentLength and optional view topology.
 */
export class GPURasterBFASTBreakpoints<
  Rows extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunks: readonly GPURasterBFASTBreakpointsProps<Rows>[];
  private readonly inputs: readonly RasterTimeSeriesScalarView[];
  private readonly outputs: readonly RasterTimeSeriesScalarView[];
  private readonly columnCount: number;
  private readonly historySliceCount: number;
  private readonly ticksPerYear: number;

  constructor(input: GPURasterBFASTBreakpointsProps<Rows>) {
    const fields = captureConstructionFields(input, [
      'id',
      'cellCount',
      'sliceCount',
      'values',
      'mask',
      'parameters',
      'dateAxis',
      'historySliceCount',
      'harmonicCount',
      'includeTrend',
      'minimumSegmentLength',
      'maximumBreakCount',
      'output'
    ]);
    const id = fields.id ?? 'raster-bfast-breakpoints';
    this.id = id;
    const props = {
      ...fields,
      dateAxis: fields.dateAxis && captureGPURasterIrregularDateAxis(id, fields.dateAxis),
      output:
        fields.output &&
        captureConstructionFields(fields.output, ['breakCount', 'breakSlices', 'validity'])
    };
    validateGraphPorts(id, props, {
      values: {required: true, viewType: 'either', formats: ['float32']},
      mask: {required: false, viewType: 'either', formats: ['uint32']},
      parameters: {required: true, viewType: 'data', formats: ['float32']},
      'dateAxis.acquisitionTimes': {required: true, viewType: 'data', formats: ['uint32x2']},
      'output.breakCount': {required: true, viewType: 'either', formats: ['uint32']},
      'output.breakSlices': {required: true, viewType: 'either', formats: ['uint32']},
      'output.validity': {required: true, viewType: 'either', formats: ['uint32']}
    });
    const {cellCount, sliceCount, minimumSegmentLength, maximumBreakCount, output} = props;
    const harmonicCount = props.harmonicCount ?? 1;
    const includeTrend = props.includeTrend ?? true;
    const historySliceCount = props.historySliceCount ?? sliceCount;
    validateCapacity(id, 'cellCount', cellCount);
    validateCapacity(id, 'sliceCount', sliceCount, 2, MAXIMUM_BFAST_MONITOR_SLICE_COUNT);
    validateCapacity(
      id,
      'harmonicCount',
      harmonicCount,
      0,
      MAXIMUM_BFAST_BREAKPOINT_HARMONIC_COUNT
    );
    validateRequirement(id, typeof includeTrend === 'boolean', 'includeTrend must be boolean');
    const columnCount = (includeTrend ? 2 : 1) + 2 * harmonicCount;
    validateCapacity(
      id,
      'historySliceCount',
      historySliceCount,
      columnCount + 1,
      Math.min(sliceCount, MAXIMUM_BFAST_BREAKPOINT_HISTORY_SLICE_COUNT)
    );
    validateCapacity(
      id,
      'minimumSegmentLength',
      minimumSegmentLength,
      columnCount + 1,
      historySliceCount
    );
    validateCapacity(id, 'maximumBreakCount', maximumBreakCount, 1, MAXIMUM_BFAST_BREAKPOINT_COUNT);
    validateCapacity(id, 'parameters.length', props.parameters.length);
    validateCapacity(id, 'values.length', props.values.length, cellCount * sliceCount);
    if (props.mask) validateCapacity(id, 'mask.length', props.mask.length, cellCount * sliceCount);
    validateCapacity(id, 'output.breakCount.length', output.breakCount.length, cellCount);
    validateCapacity(
      id,
      'output.breakSlices.length',
      output.breakSlices.length,
      cellCount * maximumBreakCount
    );
    validateCapacity(id, 'output.validity.length', output.validity.length, cellCount);
    this.columnCount = columnCount;
    this.historySliceCount = historySliceCount;
    this.ticksPerYear = resolveGPURasterIrregularDateAxis(id, props.dateAxis, sliceCount);
    this.chunks = planRasterTimeSeriesChunks(id, props, {
      values: sliceCount,
      mask: sliceCount,
      'output.breakCount': 1,
      'output.breakSlices': maximumBreakCount,
      'output.validity': 1
    });
    this.inputs = [
      props.values,
      props.parameters,
      props.dateAxis.acquisitionTimes,
      ...(props.mask ? [props.mask] : [])
    ];
    this.outputs = [output.breakCount, output.breakSlices, output.validity];
    validateRasterTimeSeriesViews(id, this.inputs, this.outputs);
    this.estimatedCommandNodeCount = this.chunks.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRasterTimeSeriesBindings(graph, this.id, [...this.inputs, ...this.outputs]);
    return this.chunks.map((chunk, chunkIndex) =>
      this.getChunkNode(graph, chunk as unknown as GPURasterBFASTBreakpointsProps, chunkIndex)
    );
  }

  private getChunkNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPURasterBFASTBreakpointsProps,
    chunkIndex: number
  ): GPUCommandNode<Parameters> {
    const {historySliceCount, columnCount} = this;
    const {mask, output, sliceCount, minimumSegmentLength, maximumBreakCount} = props;
    const shader = getRasterBFASTBreakpointsWGSL(
      sliceCount,
      historySliceCount,
      columnCount,
      minimumSegmentLength,
      maximumBreakCount,
      Boolean(mask),
      props.includeTrend ?? true
    );
    return createRasterTimeSeriesKernelNode(graph, {
      id: `${this.id}-chunk-${chunkIndex}`,
      operation: 'GPURasterBFASTBreakpoints',
      invocationCount: props.cellCount,
      workgroupSize: 8,
      bindings: [
        rasterBinding('values', props.values),
        ...(mask ? [rasterBinding('mask', mask)] : []),
        rasterBinding('parameters', props.parameters),
        getGPURasterDateAxisBinding(props.dateAxis),
        rasterBinding('breakCount', output.breakCount, true),
        rasterBinding('breakSlices', output.breakSlices, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: `${RASTER_FINITE_WGSL}
${getGPURasterDateAxisDeclarations(this.ticksPerYear, historySliceCount)}
${getRasterHarmonicTrendDesignWGSL(historySliceCount, props.includeTrend)}
${getRasterLeastSquaresWGSL(historySliceCount, columnCount)}
${shader.declarations}`,
      body: shader.body
    });
  }
}
