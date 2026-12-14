// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateParameterTarget} from '../raster-band-utils';
import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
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
  validateGraphPorts,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {splitTimeWords} from '../../dataframe-analysis/time-window-filter/time-words';
import {
  RASTER_FINITE_WGSL,
  rasterBinding as packedRasterBinding
} from '../remote-sensing/raster-kernel-utils';
import {
  MAXIMUM_RASTER_DATE_OFFSET,
  MINIMUM_RASTER_DATE_OFFSET,
  RASTER_DATE_AXIS_WORDS_WGSL,
  captureGPURasterIrregularDateAxis,
  getGPURasterDateAxisBinding,
  getGPURasterDateBoundWGSL,
  resolveGPURasterIrregularDateAxis,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';

/** Slices: lag loops run over the series inside one invocation. */
export const MAXIMUM_LAGGED_CORRELATION_SLICE_COUNT = 256;
/** Lags: each lag adds a full pass over the slices per cell. */
export const MAXIMUM_LAGGED_CORRELATION_LAG_COUNT = 64;
/** Float32 elements of the per-frame parameters: smallest usable pair count. */
export const GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH = 1;

/** Per-frame settings of {@link GPURasterLaggedCorrelation}. */
export type GPURasterLaggedCorrelationSettings = {
  /** Fewest valid `(index, cell)` pairs for a correlation; defaults to 3. */
  minimumPairCount?: number;
};

/** Packs {@link GPURasterLaggedCorrelationSettings}: `[minimumPairCount]`. */
export function getGPURasterLaggedCorrelationParameterValues(
  settings: GPURasterLaggedCorrelationSettings = {},
  target: Float32Array = new Float32Array(GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(
    'getGPURasterLaggedCorrelationParameterValues',
    target,
    GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH
  );
  target[0] = settings.minimumPairCount ?? 3;
  return target;
}

/** Packs exact signed tick offsets as low/high uint32 rows for the lagTicks view. */
export function getGPURasterLaggedCorrelationDateLagValues(
  lags: readonly bigint[],
  destination?: Uint32Array
): Uint32Array {
  const id = 'getGPURasterLaggedCorrelationDateLagValues';
  validateCapacity(id, 'lags length', lags.length, 1, MAXIMUM_LAGGED_CORRELATION_LAG_COUNT);
  const packed = destination ?? new Uint32Array(2 * lags.length);
  validateRequirement(
    id,
    packed.length >= 2 * lags.length,
    'destination must hold at least two uint32 words per lag'
  );
  const words = Array.from(lags, lag => {
    validateRequirement(
      id,
      typeof lag === 'bigint' &&
        lag >= MINIMUM_RASTER_DATE_OFFSET &&
        lag <= MAXIMUM_RASTER_DATE_OFFSET,
      'lags must be bigint tick offsets in the signed Int64 range'
    );
    const {low, high} = splitTimeWords(lag);
    return [low, high];
  });
  packed.set(words.flat());
  return packed;
}

/** Properties of {@link GPURasterLaggedCorrelation}. */
export type GPURasterLaggedCorrelationProps<Rows extends RasterScalarView = GraphDataView> = {
  id?: string;
  cellCount: number;
  sliceCount: number;
  /** Cell-major `cell * sliceCount + slice`; nonfinite samples are missing. */
  values: RasterTimeSeriesView<'float32', Rows>;
  /** Per-observation QA; zero rejects the sample. */
  mask?: RasterTimeSeriesView<'uint32', Rows>;
  /** The reference series, one value per slice on the same axis, nonfinite where missing. */
  referenceIndex: GraphDataView<'float32'>;
  /** Float32, see {@link getGPURasterLaggedCorrelationParameterValues}. */
  parameters: GraphDataView<'float32'>;
  output: {
    /** `cell * lagCount + lagIndex`: Pearson correlation on pairwise-complete samples; NaN unless status is 0. */
    correlations: RasterTimeSeriesView<'float32', Rows>;
    /** Same layout: 0 computed, 1 fewer than `minimumPairCount` pairs, 2 zero variance (every paired index or cell value equal). */
    status: RasterTimeSeriesView<'uint32', Rows>;
    /** Optional, same layout: valid pairs used. */
    pairCount?: RasterTimeSeriesView<'uint32', Rows>;
  };
} & (
  | {
      dateAxis?: undefined;
      /** Integer slice lags in `(-sliceCount, sliceCount)`. Positive lags mean the index leads. */
      lags: readonly number[];
      lagTicks?: undefined;
    }
  | {
      /** Strictly increasing dates shared by both series. */
      dateAxis: GPURasterIrregularDateAxis;
      lags?: undefined;
      /** Exact signed Int64 offsets. Pairs must match the acquisition at reference time plus lag. */
      lagTicks: GraphDataView<'uint32x2'>;
    }
);

/**
 * Pearson correlation of each cell's series with a supplied index at a fixed set of slice lags,
 * for teleconnection maps. Each lag uses only pairs where both the index and the cell are valid
 * (pairwise-complete); means and variances are taken over those pairs, not the whole series.
 *
 * Per-frame: view contents, including dated lag offsets. Compile-time: `cellCount`,
 * `sliceCount`, regular `lags`, dated lag count, date context and optional views.
 *
 * Cell-major views accept matching chunks of complete cell records; shared tables stay packed.
 */
export class GPURasterLaggedCorrelation<Rows extends RasterScalarView = GraphDataView>
  implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly props: GPURasterLaggedCorrelationProps<Rows>;
  readonly chunkPlan: RasterTimeSeriesChunkPlan;
  readonly estimatedCommandNodeCount: number;
  private readonly lagCount: number;

  constructor(props: GPURasterLaggedCorrelationProps<Rows> & {values: Rows}) {
    const captured = captureConstructionFields(props, [
      'id',
      'cellCount',
      'sliceCount',
      'values',
      'mask',
      'referenceIndex',
      'parameters',
      'dateAxis',
      'lags',
      'lagTicks',
      'output'
    ]);
    const id = captured.id ?? 'raster-lagged-correlation';
    this.id = id;
    const dateAxis =
      captured.dateAxis === undefined
        ? undefined
        : captureGPURasterIrregularDateAxis(id, captured.dateAxis);
    const snapshot = {
      ...captured,
      output:
        captured.output &&
        captureConstructionFields(captured.output, ['correlations', 'status', 'pairCount'])
    };
    const {lags, lagTicks} = captured;
    if (dateAxis) {
      validateRequirement(
        id,
        lagTicks !== undefined && lags === undefined,
        'dateAxis requires lagTicks and excludes lags'
      );
      props = Object.freeze({...snapshot, dateAxis, lags: undefined, lagTicks});
    } else {
      validateRequirement(
        id,
        lagTicks === undefined && Array.isArray(lags),
        'lags must be an array of slice offsets without lagTicks'
      );
      props = Object.freeze({
        ...snapshot,
        dateAxis: undefined,
        lags: Object.freeze(Array.from(lags)),
        lagTicks: undefined
      });
    }
    this.props = props;
    validateGraphPorts(id, props, {
      values: {required: true, viewType: 'either', formats: ['float32']},
      mask: {required: false, viewType: 'either', formats: ['uint32']},
      referenceIndex: {required: true, viewType: 'data', formats: ['float32']},
      parameters: {required: true, viewType: 'data', formats: ['float32']},
      lagTicks: {required: Boolean(dateAxis), viewType: 'data', formats: ['uint32x2']},
      'output.correlations': {required: true, viewType: 'either', formats: ['float32']},
      'output.status': {required: true, viewType: 'either', formats: ['uint32']},
      'output.pairCount': {required: false, viewType: 'either', formats: ['uint32']}
    });
    const {cellCount, sliceCount} = props;
    validateCapacity(id, 'cellCount', cellCount);
    validateCapacity(id, 'sliceCount', sliceCount, 2, MAXIMUM_LAGGED_CORRELATION_SLICE_COUNT);
    const lagCount = props.dateAxis !== undefined ? props.lagTicks.length : props.lags.length;
    this.lagCount = lagCount;
    validateCapacity(
      id,
      props.dateAxis ? 'lagTicks length' : 'lags length',
      lagCount,
      1,
      MAXIMUM_LAGGED_CORRELATION_LAG_COUNT
    );
    if (props.dateAxis !== undefined) {
      resolveGPURasterIrregularDateAxis(id, props.dateAxis, sliceCount);
    } else {
      validateRequirement(
        id,
        props.lags.every(
          lag => typeof lag === 'number' && Number.isInteger(lag) && Math.abs(lag) < sliceCount
        ),
        'lags must be integers in (-sliceCount, sliceCount)'
      );
    }
    const observations = cellCount * sliceCount;
    validateCapacity(id, 'cellCount times sliceCount', observations);
    validateRequirement(
      id,
      [props.values, props.mask].every(view => !view || view.length >= observations),
      'values and mask must hold cellCount times sliceCount entries'
    );
    validateRequirement(
      id,
      props.referenceIndex.length >= sliceCount,
      'referenceIndex must hold one entry per slice'
    );
    const lagEntries = cellCount * lagCount;
    validateRequirement(
      id,
      [props.output.correlations, props.output.status, props.output.pairCount].every(
        view => !view || view.length >= lagEntries
      ),
      'output views must hold one entry per cell and lag'
    );
    validateRequirement(
      id,
      props.parameters.length >= GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH,
      `parameters must hold ${GPU_RASTER_LAGGED_CORRELATION_PARAMETER_LENGTH} entries`
    );
    this.chunkPlan = planRasterTimeSeriesChunks(this.id, props.cellCount, {
      values: {view: props.values, entriesPerCell: props.sliceCount},
      mask: {view: props.mask, entriesPerCell: props.sliceCount},
      'output.correlations': {view: props.output.correlations, entriesPerCell: lagCount},
      'output.status': {view: props.output.status, entriesPerCell: lagCount},
      'output.pairCount': {view: props.output.pairCount, entriesPerCell: lagCount}
    });
    this.estimatedCommandNodeCount =
      this.chunkPlan.estimatedCommandNodeCount + Number(Boolean(dateAxis));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    const inputs = this.getCorrelationInputs();
    const outputs = this.getOutputs();
    const dateInputs = this.getDateInputs();
    validateRasterViews(
      id,
      [...inputs, ...dateInputs],
      outputs,
      this.chunkPlan,
      dateInputs.length
        ? [
            {inputs: dateInputs, outputs: []},
            {inputs, outputs}
          ]
        : undefined
    );
  }

  private getCorrelationInputs(): RasterScalarView[] {
    const {values, mask, referenceIndex, parameters} = this.props;
    return [values, referenceIndex, parameters, ...(mask ? [mask] : [])];
  }

  private getDateInputs(): RasterScalarView[] {
    const {props} = this;
    return props.dateAxis !== undefined ? [props.dateAxis.acquisitionTimes, props.lagTicks] : [];
  }

  private getOutputs(): RasterScalarView[] {
    const {correlations, status, pairCount} = this.props.output;
    return [correlations, status, ...(pairCount ? [pairCount] : [])];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {sliceCount: slices, values, mask, referenceIndex, parameters, lags, output} = props;
    validateRasterGraph(
      id,
      graph,
      [...this.getCorrelationInputs(), ...this.getDateInputs()],
      this.getOutputs()
    );
    const {lagCount} = this;
    const pairs =
      props.dateAxis !== undefined
        ? this.createDatePairNode(graph, props.dateAxis, props.lagTicks)
        : undefined;
    const pairedSlice = pairs
      ? `datePairs[datePairsOffset + lagIndex * ${slices}u + u32(slice)]`
      : 'slice + lag';
    const correlationNodes = createRasterTimeSeriesNodes<Parameters>(graph, this.chunkPlan, {
      id,
      operation: 'GPURasterLaggedCorrelation',
      invocationCount: props.cellCount,
      workgroupSize: 16,
      bindings: [
        rasterBinding('values', values),
        rasterBinding('referenceIndex', referenceIndex),
        rasterBinding('parameters', parameters),
        ...(mask ? [rasterBinding('mask', mask)] : []),
        ...(pairs ? [rasterBinding('datePairs', pairs.view)] : []),
        rasterBinding('correlations', output.correlations, true),
        rasterBinding('status', output.status, true),
        ...(output.pairCount ? [rasterBinding('pairCount', output.pairCount, true)] : [])
      ],
      declarations: `${RASTER_FINITE_WGSL}
${lags ? `const LAGS = array<i32, ${lagCount}>(${lags.join(', ')});` : ''}
// Exact 2^exponent for exponent in [-126, 127], built from its bits.
fn laggedCorrelationPowerOfTwo(exponent: i32) -> f32 {
  return bitcast<f32>(u32(exponent + 127i) << 23u);
}
// Two exact powers of two whose product scales a series of largest magnitude 'magnitude' into
// [0.5, 1); the exponent comes from the bits, and a subnormal maximum counts as 2^-126.
fn laggedCorrelationScaleFactors(magnitude: f32) -> vec2<f32> {
  let exponent = max(i32((bitcast<u32>(magnitude) >> 23u) & 0xffu) - 126i, -125i);
  let half = -exponent / 2i;
  return vec2<f32>(laggedCorrelationPowerOfTwo(half), laggedCorrelationPowerOfTwo(-exponent - half));
}`,
      body: `let minimumPairs = parameters[parametersOffset];
for (var lagIndex = 0u; lagIndex < ${lagCount}u; lagIndex++) {
  ${pairs ? '' : 'let lag = LAGS[lagIndex];'}
  // Pass 1: pair count and the range of each series.
  var count = 0u;
  var indexMinimum = 0.0;
  var indexMaximum = 0.0;
  var cellMinimum = 0.0;
  var cellMaximum = 0.0;
  for (var slice = 0i; slice < ${slices}i; slice++) {
    let targetSlice = ${pairedSlice};
    if (targetSlice < 0i || targetSlice >= ${slices}i) { continue; }
    let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
    let source = index * ${slices}u + u32(targetSlice);
    let cellValue = values[valuesOffset + source];
    if (!finite(indexValue) || !finite(cellValue) ${mask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
    if (count == 0u) {
      indexMinimum = indexValue;
      indexMaximum = indexValue;
      cellMinimum = cellValue;
      cellMaximum = cellValue;
    } else {
      indexMinimum = min(indexMinimum, indexValue);
      indexMaximum = max(indexMaximum, indexValue);
      cellMinimum = min(cellMinimum, cellValue);
      cellMaximum = max(cellMaximum, cellValue);
    }
    count++;
  }
  var code = 1u;
  var correlation = missing();
  if (f32(count) >= minimumPairs) {
    // Zero variance means zero spread: every paired value equal. Any other series is correlated,
    // whatever its offset. Each series is scaled by powers of two (exact) to magnitude below 1 and
    // shifted by its first paired value, so centred sums neither overflow, underflow nor lose the
    // differences of a translated series to the rounding of a large mean.
    let indexFactors = laggedCorrelationScaleFactors(max(abs(indexMinimum), abs(indexMaximum)));
    let cellFactors = laggedCorrelationScaleFactors(max(abs(cellMinimum), abs(cellMaximum)));
    var indexShift = 0.0;
    var cellShift = 0.0;
    var hasShift = false;
    var indexTotal = 0.0;
    var cellTotal = 0.0;
    for (var slice = 0i; slice < ${slices}i; slice++) {
      let targetSlice = ${pairedSlice};
      if (targetSlice < 0i || targetSlice >= ${slices}i) { continue; }
      let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
      let source = index * ${slices}u + u32(targetSlice);
      let cellValue = values[valuesOffset + source];
      if (!finite(indexValue) || !finite(cellValue) ${mask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
      let indexScaled = indexValue * indexFactors.x * indexFactors.y;
      let cellScaled = cellValue * cellFactors.x * cellFactors.y;
      if (!hasShift) {
        indexShift = indexScaled;
        cellShift = cellScaled;
        hasShift = true;
      }
      indexTotal += indexScaled - indexShift;
      cellTotal += cellScaled - cellShift;
    }
    let indexMean = indexTotal / f32(count);
    let cellMean = cellTotal / f32(count);
    var crossTotal = 0.0;
    var indexSquares = 0.0;
    var cellSquares = 0.0;
    for (var slice = 0i; slice < ${slices}i; slice++) {
      let targetSlice = ${pairedSlice};
      if (targetSlice < 0i || targetSlice >= ${slices}i) { continue; }
      let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
      let source = index * ${slices}u + u32(targetSlice);
      let cellValue = values[valuesOffset + source];
      if (!finite(indexValue) || !finite(cellValue) ${mask ? '|| mask[maskOffset + source] == 0u' : ''}) { continue; }
      let indexAnomaly = (indexValue * indexFactors.x * indexFactors.y - indexShift) - indexMean;
      let cellAnomaly = (cellValue * cellFactors.x * cellFactors.y - cellShift) - cellMean;
      crossTotal += indexAnomaly * cellAnomaly;
      indexSquares += indexAnomaly * indexAnomaly;
      cellSquares += cellAnomaly * cellAnomaly;
    }
    if (indexMinimum < indexMaximum && cellMinimum < cellMaximum && indexSquares > 0.0 && cellSquares > 0.0) {
      code = 0u;
      // Square roots taken separately, so the denominator cannot overflow.
      correlation = clamp(crossTotal / (sqrt(indexSquares) * sqrt(cellSquares)), -1.0, 1.0);
    } else {
      code = 2u;
    }
  }
  correlations[correlationsOffset + index * ${lagCount}u + lagIndex] = correlation;
  status[statusOffset + index * ${lagCount}u + lagIndex] = code;
  ${output.pairCount ? `pairCount[pairCountOffset + index * ${lagCount}u + lagIndex] = count;` : ''}
}`
    });
    return pairs ? [pairs.node, ...correlationNodes] : correlationNodes;
  }

  private createDatePairNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    dateAxis: GPURasterIrregularDateAxis,
    lagTicks: GraphDataView<'uint32x2'>
  ) {
    const {id, lagCount} = this;
    const {sliceCount} = this.props;
    const pairCount = sliceCount * lagCount;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'date pair scratch',
      pairCount * Int32Array.BYTES_PER_ELEMENT,
      'reduce sliceCount or lags length'
    );
    const view = createTransientView(graph, `${id}-date-pair-view`, 'sint32', pairCount);
    const node = createWGSLKernelNode(graph, {
      id: `${id}-date-pairs`,
      operation: 'GPURasterLaggedCorrelation',
      variant: 'date-pairs',
      invocationCount: pairCount,
      bindings: [
        getGPURasterDateAxisBinding(dateAxis),
        packedRasterBinding('lagTicks', lagTicks),
        packedRasterBinding('datePairs', view, true)
      ],
      declarations: `${RASTER_DATE_AXIS_WORDS_WGSL}
${getGPURasterDateBoundWGSL('lowerBoundRasterLagDate', 'rasterAxisWords', sliceCount, 'lower')}`,
      body: `let date = rasterAxisWords(index % ${sliceCount}u);
let lagWord = lagTicksOffset + 2u * (index / ${sliceCount}u);
let lag = vec2<u32>(lagTicks[lagWord], lagTicks[lagWord + 1u]);
let shifted = timeWordsSubtract(date, timeWordsSubtract(vec2<u32>(0u), lag));
var matchedSlice = -1i;
// A wrapped addition moves in the direction opposite to the lag.
if (timeWordsIsNegative(lag) == (timeWordsCompare(shifted, date) < 0i)) {
  let pairedSlice = lowerBoundRasterLagDate(shifted);
  if (pairedSlice < ${sliceCount}u && timeWordsCompare(rasterAxisWords(pairedSlice), shifted) == 0i) {
    matchedSlice = i32(pairedSlice);
  }
}
datePairs[datePairsOffset + index] = matchedSlice;`
    });
    return {node, view};
  }
}
