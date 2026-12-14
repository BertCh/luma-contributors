// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateParameterTarget} from '../raster-band-utils';
import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  BFAST_MISSING_SLICE,
  getRasterBFASTBreakpointsWGSL,
  MAXIMUM_BFAST_BREAKPOINT_COUNT,
  MAXIMUM_BFAST_BREAKPOINT_HARMONIC_COUNT,
  MAXIMUM_BFAST_BREAKPOINT_HISTORY_SLICE_COUNT
} from '../bfast/bfast-breakpoints-kernel';
import {getRasterBFASTMOSUMPValueWGSL} from '../bfast/bfast-mosum-kernel';
import {
  BFAST_MOSUM_CALIBRATION_HEADER_LENGTH,
  MAXIMUM_BFAST_MOSUM_QUANTILE_COUNT
} from '../bfast/bfast-mosum-parameters';
import {getBFASTStableDesignWGSL} from '../bfast/bfast-stable-design-wgsl';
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
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  RASTER_FINITE_WGSL,
  getRasterLeastSquaresWGSL,
  rasterBinding
} from '../remote-sensing/raster-kernel-utils';
import {validateRasterStorageBindings} from '../remote-sensing/raster-binding-validation';
import {
  captureGPURasterIrregularDateAxis,
  getGPURasterDateAxisBinding,
  getGPURasterDateAxisDeclarations,
  resolveGPURasterIrregularDateAxis,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';
import {getRasterHarmonicTrendDesignWGSL} from './raster-harmonic-trend-design-wgsl';

/** Slices: private arrays hold one entry per slice. */
export const MAXIMUM_BFAST_MONITOR_SLICE_COUNT = 256;
/** Per-thread QR working memory in floats (8 KiB), the bound shared with the seasonal-break fit. */
const BFAST_MONITOR_WORKING_MEMORY_FLOAT_COUNT = 2048;
/** Leaves headroom for squaring and summing the centered f32 response in a short history. */
const MAXIMUM_STABLE_HISTORY_ABSOLUTE_VALUE = 1e16;
/** Float32 elements of the per-frame parameters: period, bandwidth, critical value. */
export const GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH = 3;
/** Break slice in `output.cellSummary` when the boundary was never crossed. */
export const GPU_RASTER_BFAST_MONITOR_NO_BREAK = BFAST_MISSING_SLICE;

/** Per-frame settings of {@link GPURasterBFASTMonitor}. */
export type GPURasterBFASTMonitorSettings = {
  /** Base period of the harmonics in fractional years; 1 for an annual cycle. */
  period?: number;
  /** MOSUM bandwidth as a fraction of the valid history observations, in `(0, 1]`; bfastmonitor uses 0.25. */
  bandwidth?: number;
  /**
   * Critical value `lambda` of the boundary `lambda * sqrt(2 * log+(t / n))`. It depends on the
   * bandwidth, the monitoring horizon and the significance level; choose it from the published
   * critical-value tables for those settings. The optional p-value output uses a separate
   * caller-supplied calibration row and is independent of this crossing threshold.
   */
  criticalValue: number;
};

/** Packs {@link GPURasterBFASTMonitorSettings}: `[period, bandwidth, criticalValue]`. */
export function getGPURasterBFASTMonitorParameterValues(
  settings: GPURasterBFASTMonitorSettings,
  target: Float32Array = new Float32Array(GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(
    'getGPURasterBFASTMonitorParameterValues',
    target,
    GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH
  );
  const id = 'getGPURasterBFASTMonitorParameterValues';
  const bandwidth = Math.fround(settings.bandwidth ?? 0.25);
  validateRequirement(
    id,
    bandwidth > 0 && bandwidth <= 1,
    'bandwidth must encode float32 in (0, 1]'
  );
  validateFiniteNumber(id, 'criticalValue', settings.criticalValue, 0);
  target[0] = settings.period ?? 1;
  target[1] = bandwidth;
  target[2] = settings.criticalValue;
  return target;
}

/** Properties of {@link GPURasterBFASTMonitor}. */
export type GPURasterBFASTMonitorProps<
  Rows extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> = {
  id?: string;
  cellCount: number;
  sliceCount: number;
  /** Cell-major `cell * sliceCount + slice`; nonfinite samples are missing. */
  values: Rows;
  /** Per-observation QA; zero rejects the sample. */
  mask?: RasterTimeSeriesField<'uint32', Rows>;
  /** Float32, see {@link getGPURasterBFASTMonitorParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Packed calibration row `[bandwidth, horizon, (criticalValue, pValue)...]` of 2 to 32 pairs. Requires `output.pValue`. */
  mosumCalibration?: GraphDataView<'float32'>;
  /** Acquisition dates; the model is defined on real elapsed years. */
  dateAxis: GPURasterIrregularDateAxis;
  /** Leading candidate history slices; monitoring starts at this slice index in both modes. */
  historySliceCount: number;
  /** Optional reference-tier Bai–Perron selection of the final regime within the candidate history. */
  stableHistory?: {
    /** Minimum valid observations in every segment, at least one more than the model column count. */
    minimumSegmentLength: number;
    /** Maximum number of historical breaks considered by BIC, from 1 to 4. */
    maximumBreakCount: number;
  };
  /** Harmonics; defaults to 3, bfastmonitor's `order`. Zero omits the harmonic columns. */
  harmonicCount?: number;
  /** Include the linear trend column; defaults to true. */
  includeTrend?: boolean;
  /**
   * Reject exactly constant fixed intercept-only histories and require finite MOSUM crossings.
   * Defaults to false, retaining the original fit and crossing behavior.
   */
  strictMonitoring?: boolean;
  output: {
    /** Per cell: intercept, slope per year when `includeTrend`, then cosine and sine per harmonic, all relative to the full axis midpoint. NaN unless status is 0. */
    coefficients: RasterTimeSeriesField<'float32', Rows>;
    /** Two floats per cell: `[magnitude, maximumBoundaryRatio]`. `magnitude` is the median residual over the monitoring observations (bfastmonitor's `magnitude`); the ratio is the largest `|MOSUM| / boundary`. Both NaN unless status is 0. */
    scores: RasterTimeSeriesField<'float32', Rows>;
    /** Three words per cell: `[breakSlice, status, historyObservationCount]`. `breakSlice` is the first monitoring slice whose MOSUM crossed the boundary, or {@link GPU_RASTER_BFAST_MONITOR_NO_BREAK}. `status`: 0 monitored, 1 too few valid fixed-history observations, 2 unusable fit or residual scale, 3 automatic history selection unavailable, 4 bandwidth outside `(0, 1]`, 5 a retained value exceeds the automatic route's absolute limit of 1e16. */
    cellSummary: RasterTimeSeriesField<'uint32', Rows>;
    /** Required with `stableHistory`. First valid original slice of the selected suffix, or 0xffffffff if no partition was usable. */
    historyStart?: RasterTimeSeriesField<'uint32', Rows>;
    /** Optional `cell * (sliceCount - historySliceCount) + monitoringSlice`: MOSUM per monitoring
     * slice, NaN for missing observations. `strictMonitoring` requires finite statistics for a break. */
    process?: RasterTimeSeriesField<'float32', Rows>;
    /**
     * One two-sided, table-interpolated p-value per cell for the maximum over the monitoring
     * prefix, calibrated for the supplied planned horizon. Values above the table's last critical
     * value get its smallest probability (an upper bound); below the first, the upper bound is 1.
     * NaN with automatic history selection, trend or harmonic models, unusable fits or processes,
     * empty monitoring, invalid tables, unmatched bandwidth or a prefix longer than the calibrated horizon.
     * Requires `mosumCalibration` and an intercept-only fit for a finite result.
     */
    pValue?: RasterTimeSeriesField<'float32', Rows>;
  };
};

/**
 * BFAST Monitor (Verbesselt, Zeileis and Herold 2012) per cell on an irregular date axis: a
 * harmonic and optionally trend least-squares fit on a stable history, then OLS-MOSUM
 * monitoring of the residuals. With `strictMonitoring`, exactly constant fixed intercept-only
 * history reports status 2 and only finite statistics may establish a break. With `n` valid history
 * observations, `h = max(1, floor(bandwidth * n))` and
 * residual scale `sigma` on `n - k` degrees of freedom, the process at observation `t` is
 * `sum(residuals over the last h observations) / (sigma * sqrt(n))`, compared with
 * `lambda * sqrt(2 * log+(t / n))` where `log+` is `max(1, log)`. Windows reach back into the
 * history. Missing observations are dropped, not interpolated.
 *
 * bfast is GPL and R-only, so this is written from the published definitions; no code was copied.
 * The caller supplies `lambda`. Optional p-values for fixed history invert caller-supplied quantiles
 * of the same two-sided boundary statistic through a planned horizon. A shorter observed
 * prefix uses that horizon's upper-tail calibration conservatively. This asymptotic calibration
 * applies to intercept-only fits (`harmonicCount: 0`, `includeTrend: false`), under a stable,
 * homoskedastic null with a history and horizon chosen before monitoring.
 *
 * Reference-tier `stableHistory` fits every admissible interval in at most 32 candidate slices.
 * It uses the retrospective breakpoint search's Gaussian BIC and selects the final regime, or
 * the whole usable history if BIC selects no breaks. Its MOSUM is computed from that suffix and
 * monitoring observations only. The selected model's p-value is unavailable with the supplied
 * fixed-history calibration. Fixed-history mode uses all valid observations before `historySliceCount`.
 * The automatic route reports status 5 if a usable retained history or monitoring value exceeds
 * 1e16 in absolute value. This bounds response squaring in the float32 refit.
 *
 * Cell-major fields accept packed views or matching vector chunks of complete cell records.
 * Shared date, model, parameter and calibration tables remain packed.
 *
 * Per-frame: input view contents, including `parameters` and `mosumCalibration`. Compile-time:
 * `cellCount`, `sliceCount`, `historySliceCount`, `harmonicCount`, `includeTrend`, `stableHistory`,
 * `strictMonitoring`, calibration row length, and which optional views exist.
 */
export class GPURasterBFASTMonitor<
  Rows extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunkProps: readonly GPURasterBFASTMonitorProps<Rows>[];
  readonly harmonicCount: number;
  readonly includeTrend: boolean;
  readonly columnCount: number;
  readonly props: GPURasterBFASTMonitorProps<Rows>;
  private readonly capturedProps: GPURasterBFASTMonitorProps<Rows>;
  private readonly ticksPerYear: number;
  private readonly quantileCount: number;
  private readonly supportsMOSUMCalibration: boolean;

  constructor(input: GPURasterBFASTMonitorProps<Rows>) {
    const fields = captureConstructionFields(input, [
      'id',
      'cellCount',
      'sliceCount',
      'values',
      'mask',
      'parameters',
      'mosumCalibration',
      'dateAxis',
      'historySliceCount',
      'stableHistory',
      'harmonicCount',
      'includeTrend',
      'strictMonitoring',
      'output'
    ]);
    const id = fields.id ?? 'raster-bfast-monitor';
    const {stableHistory} = fields;
    validateRequirement(
      id,
      fields.strictMonitoring === undefined || typeof fields.strictMonitoring === 'boolean',
      'strictMonitoring must be a boolean when supplied'
    );
    validateRequirement(
      id,
      stableHistory === undefined ||
        (stableHistory !== null &&
          typeof stableHistory === 'object' &&
          !Array.isArray(stableHistory)),
      'stableHistory must be a map with minimumSegmentLength and maximumBreakCount'
    );
    const props = Object.freeze({
      ...fields,
      stableHistory:
        stableHistory &&
        captureConstructionFields(stableHistory, ['minimumSegmentLength', 'maximumBreakCount']),
      dateAxis: fields.dateAxis && captureGPURasterIrregularDateAxis(id, fields.dateAxis),
      output:
        fields.output &&
        captureConstructionFields(fields.output, [
          'coefficients',
          'scores',
          'cellSummary',
          'historyStart',
          'process',
          'pValue'
        ])
    });
    validateGraphPorts(id, props, {
      values: {required: true, viewType: 'either', formats: ['float32']},
      mask: {required: false, viewType: 'either', formats: ['uint32']},
      parameters: {required: true, viewType: 'data', formats: ['float32']},
      mosumCalibration: {required: false, viewType: 'data', formats: ['float32']},
      'dateAxis.acquisitionTimes': {required: true, viewType: 'data', formats: ['uint32x2']},
      'output.coefficients': {required: true, viewType: 'either', formats: ['float32']},
      'output.scores': {required: true, viewType: 'either', formats: ['float32']},
      'output.cellSummary': {required: true, viewType: 'either', formats: ['uint32']},
      'output.historyStart': {required: false, viewType: 'either', formats: ['uint32']},
      'output.process': {required: false, viewType: 'either', formats: ['float32']},
      'output.pValue': {required: false, viewType: 'either', formats: ['float32']}
    });
    this.id = id;
    this.props = input;
    this.capturedProps = props;
    this.harmonicCount = props.harmonicCount ?? 3;
    this.includeTrend = props.includeTrend ?? true;
    this.supportsMOSUMCalibration =
      !props.stableHistory && this.harmonicCount === 0 && !this.includeTrend;
    this.columnCount = (this.includeTrend ? 2 : 1) + 2 * this.harmonicCount;
    const {sliceCount: slices, historySliceCount: history} = props;
    validateCapacity(id, 'cellCount', props.cellCount);
    validateCapacity(id, 'sliceCount', slices, 2, MAXIMUM_BFAST_MONITOR_SLICE_COUNT);
    validateCapacity(id, 'harmonicCount', this.harmonicCount, 0);
    validateCapacity(id, 'historySliceCount', history, 1, slices - 1);
    const columns = this.columnCount;
    validateRequirement(
      id,
      Boolean(props.stableHistory) === Boolean(props.output.historyStart),
      'stableHistory and output.historyStart must be supplied together'
    );
    if (props.stableHistory) {
      validateCapacity(
        id,
        'harmonicCount',
        this.harmonicCount,
        0,
        MAXIMUM_BFAST_BREAKPOINT_HARMONIC_COUNT
      );
      validateRequirement(
        id,
        typeof this.includeTrend === 'boolean',
        'includeTrend must be boolean'
      );
      validateCapacity(
        id,
        'historySliceCount with stableHistory',
        history,
        columns + 1,
        Math.min(slices - 1, MAXIMUM_BFAST_BREAKPOINT_HISTORY_SLICE_COUNT)
      );
      validateCapacity(
        id,
        'stableHistory.minimumSegmentLength',
        props.stableHistory.minimumSegmentLength,
        columns + 1,
        history
      );
      validateCapacity(
        id,
        'stableHistory.maximumBreakCount',
        props.stableHistory.maximumBreakCount,
        1,
        MAXIMUM_BFAST_BREAKPOINT_COUNT
      );
      validateCapacity(
        id,
        'output.historyStart.length',
        props.output.historyStart!.length,
        props.cellCount
      );
    }
    validateRequirement(
      id,
      Math.max(
        history * columns + columns * columns + 2 * columns + 8,
        history * columns + 3 * slices + columns + 64
      ) <= BFAST_MONITOR_WORKING_MEMORY_FLOAT_COUNT,
      `per-thread QR working memory (historySliceCount ${history}, ${columns} coefficients) must fit ${BFAST_MONITOR_WORKING_MEMORY_FLOAT_COUNT} floats`
    );
    const observations = props.cellCount * slices;
    validateCapacity(id, 'cellCount times sliceCount', observations);
    validateRequirement(
      id,
      [props.values, props.mask].every(view => !view || view.length >= observations),
      'values and mask must hold cellCount times sliceCount entries'
    );
    validateRequirement(
      id,
      props.output.coefficients.length >= props.cellCount * columns,
      `output.coefficients must hold ${columns} entries per cell`
    );
    validateRequirement(
      id,
      props.output.scores.length >= props.cellCount * 2,
      'output.scores must hold two entries per cell'
    );
    validateRequirement(
      id,
      props.output.cellSummary.length >= props.cellCount * 3,
      'output.cellSummary must hold three entries per cell'
    );
    validateRequirement(
      id,
      !props.output.process || props.output.process.length >= props.cellCount * (slices - history),
      'output.process must hold one entry per cell and monitoring slice'
    );
    validateRequirement(
      id,
      props.parameters.length >= GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH,
      `parameters must hold ${GPU_RASTER_BFAST_MONITOR_PARAMETER_LENGTH} entries`
    );
    validateRequirement(
      id,
      Boolean(props.mosumCalibration) === Boolean(props.output.pValue),
      'mosumCalibration and output.pValue must be supplied together'
    );
    this.quantileCount = props.mosumCalibration
      ? (props.mosumCalibration.length - BFAST_MOSUM_CALIBRATION_HEADER_LENGTH) / 2
      : 0;
    if (props.mosumCalibration) {
      validateSinglePackedView(props.mosumCalibration, ['float32'], `${id} mosumCalibration`, id);
      validateCapacity(
        id,
        'mosumCalibration quantile count (two header floats and two floats per quantile)',
        this.quantileCount,
        2,
        MAXIMUM_BFAST_MOSUM_QUANTILE_COUNT
      );
    }
    if (props.output.pValue) {
      validateCapacity(id, 'output.pValue.length', props.output.pValue.length, props.cellCount);
    }
    this.ticksPerYear = resolveGPURasterIrregularDateAxis(id, props.dateAxis, slices);
    this.chunkProps = planRasterTimeSeriesChunks(id, props, {
      values: props.sliceCount,
      mask: props.sliceCount,
      'output.coefficients': this.columnCount,
      'output.scores': 2,
      'output.cellSummary': 3,
      'output.historyStart': 1,
      'output.process': props.sliceCount - props.historySliceCount,
      'output.pValue': 1
    });
    this.estimatedCommandNodeCount =
      this.chunkProps.length *
      (1 + Number(Boolean(props.stableHistory)) + Number(this.quantileCount > 0));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRasterTimeSeriesViews(id, this.getInputs(), this.getOutputs());
  }

  private getInputs(): RasterTimeSeriesScalarView[] {
    const {values, mask, parameters, mosumCalibration, dateAxis} = this.capturedProps;
    return [
      values,
      parameters,
      ...(mosumCalibration ? [mosumCalibration] : []),
      ...(mask ? [mask] : []),
      dateAxis.acquisitionTimes
    ];
  }

  private getOutputs(): RasterTimeSeriesScalarView[] {
    const {coefficients, scores, cellSummary, historyStart, process, pValue} =
      this.capturedProps.output;
    return [
      coefficients,
      scores,
      cellSummary,
      ...(historyStart ? [historyStart] : []),
      ...(process ? [process] : []),
      ...(pValue ? [pValue] : [])
    ];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRasterTimeSeriesBindings(graph, this.id, [...this.getInputs(), ...this.getOutputs()]);
    const {output, sliceCount, historySliceCount} = this.capturedProps;
    if (this.quantileCount && this.supportsMOSUMCalibration && !output.process) {
      const maximumChunkCells = this.chunkProps.reduce(
        (largest, chunk) => Math.max(largest, chunk.cellCount),
        0
      );
      const monitoringSliceCount = sliceCount - historySliceCount;
      validateRasterStorageBindings(graph, this.id, [], {
        'MOSUM calibration process scratch':
          maximumChunkCells * monitoringSliceCount * Float32Array.BYTES_PER_ELEMENT
      });
    }
    return this.chunkProps.flatMap((props, chunkIndex) =>
      this.getChunkCommandNodes(graph, {
        ...props,
        id: `${this.id}-chunk-${chunkIndex}`
      } as unknown as GPURasterBFASTMonitorProps)
    );
  }

  private getChunkCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPURasterBFASTMonitorProps
  ): readonly GPUCommandNode<Parameters>[] {
    const {columnCount: columns, includeTrend} = this;
    const id = props.id!;
    const {
      sliceCount: slices,
      historySliceCount: history,
      values,
      mask,
      parameters,
      mosumCalibration,
      stableHistory,
      strictMonitoring
    } = props;
    const monitoringSlices = slices - history;
    const process =
      props.output.process ??
      (mosumCalibration && this.supportsMOSUMCalibration
        ? createTransientView(
            graph,
            `${id}-calibration-process`,
            'float32',
            props.cellCount * monitoringSlices
          )
        : undefined);
    const output = {...props.output, process};
    const inputBindings = [
      rasterBinding('values', values),
      rasterBinding('parameters', parameters),
      ...(mask ? [rasterBinding('mask', mask)] : []),
      getGPURasterDateAxisBinding(props.dateAxis)
    ];
    const nodes: GPUCommandNode<Parameters>[] = [];
    const fitStableTrend = Boolean(stableHistory && includeTrend);
    const fitStableHarmonics = Boolean(stableHistory && this.harmonicCount);
    const checkConstantHistory = strictMonitoring && !stableHistory && columns === 1;
    const stableDesign = stableHistory
      ? getBFASTStableDesignWGSL(this.ticksPerYear, fitStableTrend, fitStableHarmonics)
      : '';
    if (stableHistory && output.historyStart) {
      const selection = getRasterBFASTBreakpointsWGSL(
        slices,
        history,
        columns,
        stableHistory.minimumSegmentLength,
        stableHistory.maximumBreakCount,
        Boolean(mask),
        includeTrend,
        'historyStart'
      );
      nodes.push(
        createRasterTimeSeriesKernelNode<Parameters>(graph, {
          id: `${id}-stable-history`,
          operation: 'GPURasterBFASTMonitor',
          variant: 'stable-history',
          invocationCount: props.cellCount,
          workgroupSize: 8,
          bindings: [
            ...inputBindings,
            rasterBinding('historyStart', output.historyStart, true),
            rasterBinding('cellSummary', output.cellSummary, true)
          ],
          declarations: `${RASTER_FINITE_WGSL}
${getGPURasterDateAxisDeclarations(this.ticksPerYear, history)}
${stableDesign}
${getRasterLeastSquaresWGSL(history, columns)}
${selection.declarations}`,
          body: selection.body
        })
      );
    }
    const observedValue = `values[valuesOffset + index * ${slices}u + slice]`;
    const stableTurns = fitStableHarmonics ? 'turns' : '0.0';
    const updateBoundary = `largestRatio = max(largestRatio, abs(processValue) / boundary);
    if (breakAt == ${GPU_RASTER_BFAST_MONITOR_NO_BREAK}u && abs(processValue) > boundary) { breakAt = slicesUsed[position]; }`;
    const monitor = createRasterTimeSeriesKernelNode<Parameters>(graph, {
      id,
      operation: 'GPURasterBFASTMonitor',
      invocationCount: props.cellCount,
      workgroupSize: 8,
      bindings: [
        ...inputBindings,
        rasterBinding('coefficients', output.coefficients, true),
        rasterBinding('scores', output.scores, true),
        rasterBinding('cellSummary', output.cellSummary, true),
        ...(output.process ? [rasterBinding('process', output.process, true)] : [])
      ],
      declarations: `${RASTER_FINITE_WGSL}
${getGPURasterDateAxisDeclarations(this.ticksPerYear, slices)}
${stableHistory ? stableDesign : getRasterHarmonicTrendDesignWGSL(slices, includeTrend)}
${getRasterLeastSquaresWGSL(history, columns)}
fn getLogPlus(value: f32) -> f32 { return select(1.0, log(value), value > 2.718281828459045); }
fn getSortedMedian(observations: ptr<function, array<f32, ${monitoringSlices}>>, count: u32) -> f32 {
  for (var outer = 1u; outer < count; outer++) {
    let item = (*observations)[outer];
    var inner = outer;
    while (inner > 0u && (*observations)[inner - 1u] > item) { (*observations)[inner] = (*observations)[inner - 1u]; inner--; }
    (*observations)[inner] = item;
  }
  if (count % 2u == 1u) { return (*observations)[count / 2u]; }
  return 0.5 * ((*observations)[count / 2u - 1u] + (*observations)[count / 2u]);
}`,
      body: `${stableHistory ? '' : 'fillRasterSliceYears();\n'}let period = parameters[parametersOffset];
let bandwidth = parameters[parametersOffset + 1u];
let bandwidthBits = bitcast<u32>(bandwidth);
let validBandwidth = bandwidthBits > 0u && bandwidthBits <= 0x3f800000u;
let criticalValue = parameters[parametersOffset + 2u];
var slicesUsed: array<u32, ${slices}>;
var total = 0u;
var historyTotal = 0u;
var design: array<f32, ${history * columns}>;
var response: array<f32, ${history}>;
${checkConstantHistory ? 'var historyReference = 0.0;\nvar constantHistory = true;\n' : ''}${
  stableHistory
    ? `let selectedHistoryStart = cellSummary[cellSummaryOffset + index * 3u];
var historyOrigin = 0.0;
var responseLimitExceeded = false;
`
    : ''
}for (var slice = ${stableHistory ? 'selectedHistoryStart' : '0u'}; slice < ${slices}u; slice++) {
  let source = index * ${slices}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${mask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
  slicesUsed[total] = slice;
  total++;
  ${
    stableHistory
      ? `responseLimitExceeded = responseLimitExceeded || abs(value) > ${MAXIMUM_STABLE_HISTORY_ABSOLUTE_VALUE}.0;
  `
      : ''
  }if (slice < ${history}u) {
    ${
      checkConstantHistory
        ? `if (historyTotal == 0u) { historyReference = value; }
    constantHistory = constantHistory && value == historyReference;
    `
        : ''
    }historyTotal++;
    ${
      stableHistory
        ? `if (historyTotal == 1u) { historyOrigin = value; }
    response[slice] = value - historyOrigin;`
        : `response[slice] = value;
    for (var column = 0u; column < ${columns}u; column++) { design[column * ${history}u + slice] = getHarmonicTrendColumn(slice, column, period); }`
    }
  }
}
var code = ${stableHistory ? `select(1u, 3u, selectedHistoryStart == ${BFAST_MISSING_SLICE}u)` : '1u'};
var fit: LeastSquaresResult;
var scale = 0.0;
${fitStableTrend ? 'var historyTrendSpan = 1.0;\n' : ''}${fitStableHarmonics ? 'var phaseOrigin = vec2<u32>(0u);\n' : ''}if (validBandwidth && historyTotal > ${columns}u${stableHistory ? ' && !responseLimitExceeded' : ''}) {
  ${
    stableHistory
      ? `${fitStableHarmonics ? 'phaseOrigin = rasterAxisWords(selectedHistoryStart);\n  ' : ''}${
          fitStableTrend
            ? `// Normalize elapsed ticks without translating small positive coordinates toward -0.5.
  let lastHistorySlice = slicesUsed[historyTotal - 1u];
  historyTrendSpan = bfastElapsedTicks(lastHistorySlice, selectedHistoryStart);
  var exactlyLinear = true;
  `
            : ''
        }for (var position = 0u; position < historyTotal; position++) {
    let slice = slicesUsed[position];
    ${fitStableHarmonics ? 'let turns = bfastSeasonalTurns(rasterAxisWords(slice), phaseOrigin, period);\n    ' : ''}${
      fitStableTrend
        ? `let trend = bfastElapsedTicks(slice, selectedHistoryStart) / historyTrendSpan;
    // The endpoint secant certifies a zero-scale line to the precision of the design.
    exactlyLinear = exactlyLinear && response[slice] == trend * response[lastHistorySlice];
    `
        : ''
    }for (var column = 0u; column < ${columns}u; column++) {
      design[column * ${history}u + slice] = bfastStableDesignColumn(column, ${fitStableTrend ? 'trend' : '0.0'}, ${stableTurns});
    }
  }
  `
      : ''
  }${
    fitStableTrend
      ? 'if (!exactlyLinear) { fit = leastSquares(design, response); }'
      : checkConstantHistory
        ? 'if (!constantHistory) { fit = leastSquares(design, response); }'
        : 'fit = leastSquares(design, response);'
  }
  scale = sqrt(fit.residual / f32(historyTotal - ${columns}u));
  code = select(2u, 0u, fit.valid && finite(scale) && scale > 0.0);
}
${stableHistory ? 'if (responseLimitExceeded) { code = 5u; }\n' : ''}if (!validBandwidth) { code = 4u; }
${
  stableHistory
    ? `var publishedIntercept = 0.0;
${fitStableTrend ? 'var publishedSlope = 0.0;\n' : ''}${fitStableHarmonics ? 'var midpointTurns = 0.0;\n' : ''}if (code == 0u) {
  publishedIntercept = fit.coefficients[0] + historyOrigin;
  ${
    fitStableTrend
      ? `publishedSlope = fit.coefficients[1] / (historyTrendSpan * RASTER_AXIS_YEARS_PER_TICK);
  let midpointTrend = timeWordsDifferenceToF32(rasterAxisMidpoint(), rasterAxisWords(selectedHistoryStart)) / historyTrendSpan;
  publishedIntercept += midpointTrend * fit.coefficients[1];
  if (!finite(publishedSlope)) { code = 2u; }
  `
      : ''
  }${fitStableHarmonics ? 'midpointTurns = bfastSeasonalTurns(rasterAxisMidpoint(), phaseOrigin, period);\n  ' : ''}if (!finite(publishedIntercept)) { code = 2u; }
}
`
    : ''
}for (var column = 0u; column < ${columns}u; column++) {
  ${
    stableHistory
      ? `var coefficient = select(fit.coefficients[column], publishedIntercept, column == 0u);
  ${fitStableTrend ? 'if (column == 1u) { coefficient = publishedSlope; }\n  ' : ''}${
    fitStableHarmonics
      ? `if (column >= ${includeTrend ? 2 : 1}u) {
    let harmonicColumn = column + ${includeTrend ? 0 : 1}u;
    let first = column - harmonicColumn % 2u;
    let basis = bfastSeasonalBasis(midpointTurns, harmonicColumn / 2u);
    let cosine = fit.coefficients[first];
    let sine = fit.coefficients[first + 1u];
    coefficient = select(sine * basis.x - cosine * basis.y, cosine * basis.x + sine * basis.y, harmonicColumn % 2u == 0u);
  }
  `
      : ''
  }`
      : ''
  }coefficients[coefficientsOffset + index * ${columns}u + column] = select(missing(), ${stableHistory ? 'coefficient' : 'fit.coefficients[column]'}, code == 0u);
}
${
  output.process
    ? `for (var monitoringSlice = 0u; monitoringSlice < ${monitoringSlices}u; monitoringSlice++) { process[processOffset + index * ${monitoringSlices}u + monitoringSlice] = missing(); }`
    : ''
}
var breakAt = ${GPU_RASTER_BFAST_MONITOR_NO_BREAK}u;
var largestRatio = 0.0;
var monitoredMedian = missing();
if (code == 0u) {
  var residuals: array<f32, ${slices}>;
  var monitored: array<f32, ${monitoringSlices}>;
  var monitoredTotal = 0u;
  for (var position = 0u; position < total; position++) {
    let slice = slicesUsed[position];
    var prediction = 0.0;
    ${
      stableHistory
        ? `${fitStableHarmonics ? 'let turns = bfastSeasonalTurns(rasterAxisWords(slice), phaseOrigin, period);\n    ' : ''}${fitStableTrend ? 'let trend = bfastElapsedTicks(slice, selectedHistoryStart) / historyTrendSpan;\n    ' : ''}for (var column = 0u; column < ${columns}u; column++) {
      prediction += fit.coefficients[column] * bfastStableDesignColumn(column, ${fitStableTrend ? 'trend' : '0.0'}, ${stableTurns});
    }`
        : `for (var column = 0u; column < ${columns}u; column++) { prediction += fit.coefficients[column] * getHarmonicTrendColumn(slice, column, period); }`
    }
    residuals[position] = ${stableHistory ? `(${observedValue} - historyOrigin)` : observedValue} - prediction;
    if (position >= historyTotal) { monitored[monitoredTotal] = residuals[position]; monitoredTotal++; }
  }
  let bandwidthCount = max(1u, u32(floor(bandwidth * f32(historyTotal))));
  let processScale = scale * sqrt(f32(historyTotal));
  for (var position = historyTotal; position < total; position++) {
    var windowTotal = 0.0;
    let windowStart = position + 1u - min(bandwidthCount, position + 1u);
    for (var entry = windowStart; entry <= position; entry++) { windowTotal += residuals[entry]; }
    let processValue = windowTotal / processScale;
    let boundary = criticalValue * sqrt(2.0 * getLogPlus(f32(position + 1u) / f32(historyTotal)));
    ${
      strictMonitoring
        ? `if (finite(processValue)) {
      ${updateBoundary}
    }`
        : updateBoundary
    }
    ${output.process ? `process[processOffset + index * ${monitoringSlices}u + slicesUsed[position] - ${history}u] = processValue;` : ''}
  }
  if (monitoredTotal > 0u) { monitoredMedian = getSortedMedian(&monitored, monitoredTotal); }
}
scores[scoresOffset + index * 2u] = select(missing(), monitoredMedian, code == 0u);
scores[scoresOffset + index * 2u + 1u] = select(missing(), largestRatio, code == 0u);
cellSummary[cellSummaryOffset + index * 3u] = breakAt;
cellSummary[cellSummaryOffset + index * 3u + 1u] = code;
cellSummary[cellSummaryOffset + index * 3u + 2u] = historyTotal;`
    });
    nodes.push(monitor);
    if (!mosumCalibration || !output.pValue) return nodes;
    const pValueBinding = rasterBinding('pValue', output.pValue, true);
    const calibrationProcess = this.supportsMOSUMCalibration ? process : undefined;
    nodes.push(
      createRasterTimeSeriesKernelNode<Parameters>(graph, {
        id: `${id}-mosum-p-value`,
        operation: 'GPURasterBFASTMonitor',
        variant: 'mosum-p-value',
        invocationCount: props.cellCount,
        workgroupSize: 8,
        bindings: calibrationProcess
          ? [
              rasterBinding('values', values),
              ...(mask ? [rasterBinding('mask', mask)] : []),
              rasterBinding('parameters', parameters),
              rasterBinding('cellSummary', output.cellSummary),
              rasterBinding('process', calibrationProcess),
              rasterBinding('mosumCalibration', mosumCalibration),
              pValueBinding
            ]
          : [pValueBinding],
        declarations: RASTER_FINITE_WGSL,
        body: calibrationProcess
          ? getRasterBFASTMOSUMPValueWGSL(slices, history, this.quantileCount, Boolean(mask))
          : 'pValue[pValueOffset + index] = missing();'
      })
    );
    return nodes;
  }
}
