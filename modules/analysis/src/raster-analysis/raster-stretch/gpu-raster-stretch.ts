// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {clamp} from '@math.gl/core/matrix';
import {
  createTransientView,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  getRasterAlgebraValueWGSL,
  validateRasterAlgebraCount,
  validateRasterAlgebraGraph,
  validateRasterAlgebraNoData,
  validateRasterAlgebraView
} from '../raster-algebra/raster-algebra-utils';
import {
  GPU_RASTER_STRETCH_MAXIMUM_EXTENT,
  GPU_RASTER_STRETCH_PARAMETER_LENGTH,
  GPU_RASTER_STRETCH_STATISTICS_LENGTH
} from './raster-stretch-parameters';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {
  validateRasterFractionalBindingByteLength,
  validateRasterFractionalWritableViews
} from '../fractional-coverage/raster-fractional-tile-kernel';
import {validateRasterGrid} from '../raster-band-utils';
import type {RasterAlgebraAtLeastOne} from '../raster-algebra/raster-algebra-output';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../analysis-core/kernels/wgsl-common';

import {
  getRasterAlgebraInputNodes,
  getRasterAlgebraInputViews,
  getRasterAlgebraInputBindingViews,
  validateRasterAlgebraInputBindings,
  isRasterAlgebraBand,
  validateRasterAlgebraInput
} from '../raster-algebra/raster-algebra-input';

const OPERATION = 'GPURasterStretch';
const DEFAULT_BIN_COUNT = 1024;
const DEFAULT_LUT_SIZE = 256;
const MAXIMUM_PALETTE_SIZE = 65536;
/** Each rank search halves the inclusive bin interval at most 16 times. @internal */
export const GPU_RASTER_STRETCH_MAXIMUM_RANK_SEARCH_STEPS = 16;
/** Maximum admitted histogram bins; independent of the palette size. @internal */
export const GPU_RASTER_STRETCH_MAXIMUM_HISTOGRAM_BIN_COUNT =
  2 ** GPU_RASTER_STRETCH_MAXIMUM_RANK_SEARCH_STEPS;
const STATISTICS_WORKGROUP_SIZE = 256;
/** Cells each thread folds into registers before the workgroup combines its tile. */
const REDUCE_CELLS_PER_THREAD = 16;

/** Normalize endpoints before differencing; opposite finite extremes can have an infinite span. */
const STRETCH_DOMAIN_WGSL = /* wgsl */ `
${SCALED_QUOTIENT_WGSL}
fn getStretchDomainFraction(value: f32, lower: f32, upper: f32) -> f32 {
  if (!(upper > lower) || value <= lower) { return 0.0; }
  if (value >= upper) { return 1.0; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  let scaledValue = ldexp(value, -exponent);
  return getScaledQuotient(scaledValue - scaledLower, scaledUpper - scaledLower, 1.0, 0);
}
fn getStretchDomainStep(lower: f32, upper: f32, divisor: f32) -> f32 {
  if (!(upper > lower)) { return 0.0; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  return getScaledQuotient(scaledUpper - scaledLower, divisor, 1.0, exponent);
}
fn getStretchDomainValue(fraction: f32, lower: f32, upper: f32) -> f32 {
  if (fraction <= 0.0) { return lower; }
  if (fraction >= 1.0) { return upper; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  return ldexp(mix(scaledLower, scaledUpper, fraction), exponent);
}
`;

/** Caller-owned outputs of {@link GPURasterStretch}. At least one is required. */
export type GPURasterStretchOutput = RasterAlgebraAtLeastOne<{
  /** Stretched value per cell in `[0, 1]`; NaN for nodata. At least `grid.width * grid.height` rows. */
  stretched?: GraphDataView<'float32'>;
  /** Packed rgba8 per cell (`r | g << 8 | b << 16 | a << 24`); 0 for nodata. Requires `palette`. */
  colors?: GraphDataView<'uint32'>;
  /** Stretch curve sampled at `lutSize` evenly spaced values across `[lo, hi]`. */
  lut?: GraphDataView<'float32'>;
  /** `lut` mapped through the palette, `lutSize` rows. Requires `palette`. */
  lutColors?: GraphDataView<'uint32'>;
  /** Histogram of the included valid cells inside the domain; exactly `binCount` rows. */
  histogram?: GraphDataView<'uint32'>;
  /** Eight rows `[domainMinimum, domainMaximum, lo, hi, validCount, binWidth, 0, 0]` (see `GPU_RASTER_STRETCH_STATISTICS_INDEX`). */
  statistics?: GraphDataView<'float32'>;
  /** Exact included finite-cell count as one uint32, including counts above 2^24. */
  validCount?: GraphDataView<'uint32'>;
}>;

/**
 * Properties for {@link GPURasterStretch}.
 *
 * Per-frame (no recompile): `values` contents, `regionMask` contents, `palette` contents and
 * `parameters` written with `getGPURasterStretchParameterValues`. Topology: the `grid` size,
 * `binCount`, `lutSize`, `noDataValue`, palette size, band metadata, and which views exist.
 */
export type GPURasterStretchProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'raster-stretch'`. */
  id?: string;
  /** Published band (validity, native nodata and calibration honoured), or legacy row-major float values. */
  values: GraphDataView<'float32'> | GPURasterBand;
  /** Raster grid: its width and height (each in `[1, 2^24]`) size the kernels. */
  grid: GPURasterMetadata;
  /** Optional finite nodata sentinel for legacy values; bands use their own native sentinel. */
  noDataValue?: number;
  /** Optional input row filter over the raster: nonzero keeps the cell, zero marks no-data. */
  mask?: GraphDataView<'uint32'>;
  /** Optional per-frame region mask per cell; nonzero cells contribute to statistics. */
  regionMask?: GraphDataView<'uint32'>;
  /** Per-frame float32 view of {@link GPU_RASTER_STRETCH_PARAMETER_LENGTH} values. */
  parameters: GraphDataView<'float32'>;
  /** Optional packed rgba8 palette; its length is the palette size (topology), contents per frame. */
  palette?: GraphDataView<'uint32'>;
  /** Histogram bins, integer in `[16, 65536]`. Defaults to 1024. */
  binCount?: number;
  /** Lookup-table samples, integer in `[2, 65536]`. Defaults to 256. */
  lutSize?: number;
  /** Caller-owned outputs. */
  output: GPURasterStretchOutput;
};

type RasterStretchSnapshot<
  Output extends Partial<GPURasterStretchOutput> = GPURasterStretchOutput
> = Readonly<Omit<GPURasterStretchProps, 'output'> & {output: Readonly<Output>}>;

function validateRasterStretchOutputSelection(
  id: string,
  props: RasterStretchSnapshot<Partial<GPURasterStretchOutput>>
): asserts props is RasterStretchSnapshot {
  if (!props.output || Object.values(props.output).every(view => !view)) {
    throw new Error(`${id} needs at least one output`);
  }
}

/**
 * Raster contrast stretch and colormap helper: linear, percentile and histogram-equalization
 * stretches of a float32 raster, computed on the GPU with integer atomics only (deterministic).
 *
 * Pipeline: (1) exact min/max of the included valid finite cells through order-preserving u32
 * keys, (2) a `binCount` histogram over the domain, (3) an inclusive `GPUScan` CDF, (4) a finalize
 * kernel finding the stretch bounds `lo`/`hi` and the statistics row, (5) a lookup table and
 * (6) a per-cell apply step producing `stretched` and `colors`.
 *
 * Semantics:
 * - Statistics include cells that are inside the `window`, nonzero in `regionMask`, not nodata and
 *   finite (infinities are values for the apply step, where they clamp to 0 or 1, but are excluded
 *   from min/max and the histogram). The apply step always runs on every cell.
 * - Histogram bins are equal-width over the domain; the last bin includes the maximum. Cells outside
 *   an explicit domain are not counted.
 * - Percentile bounds use the rank rule of the published `GPURasterGlobalPercentile`: the bin that
 *   holds order statistic `floor((N - 1) * p)` of the `N` counted cells, reported at its centre, so
 *   `lo`/`hi` are within half a bin width (`binWidth`) of that order statistic. With an automatic
 *   domain, `p = 0` and `p = 1` are the exact minimum and maximum. This is not NumPy's default
 *   (linear between order statistics): ten values 0, 10, ..., 90 at `p = 0.98` give 80.02 here and
 *   88.2 in NumPy.
 * - Equalization uses the rule of the published `GPURasterContrast` (and OpenCV `equalizeHist`):
 *   `(cdf[bin] - cdfFirst) / (total - cdfFirst)`, where `cdfFirst` is the cumulative count of the
 *   first occupied bin. It depends only on ranks: the smallest value maps to 0, the largest to 1,
 *   and three equally frequent values map to 0, 0.5 and 1. When all counted cells fall in one bin
 *   the mapping is the linear one over the domain.
 * - After the mode, `t` goes through the display gamma `t ** (1 / gamma)` (`gamma > 1` brightens, as in
 *   rio-color and GIMP levels) and then the sigmoidal contrast. GDAL has no gamma; its
 *   `-exponent e` option (`gdal_translate`, VRT) is `t ** e`, so it equals `gamma: 1 / e`.
 * - A degenerate range (`lo >= hi`, e.g. a constant raster, or no included cell for percentile and
 *   equalize) maps values below `lo` to 0, above `hi` to 1 and equal values to 0.5, skipping gamma
 *   and sigmoid.
 * - With no included cell and an automatic domain, `statistics` holds NaN domain and bounds and
 *   `validCount` 0; valid cells then use the degenerate mapping against `lo = hi = 0`.
 */
export class GPURasterStretch implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: RasterStretchSnapshot;
  /** Histogram bin count. */
  readonly binCount: number;
  /** Lookup table size. */
  readonly lutSize: number;

  constructor(inputProps: GPURasterStretchProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'values',
      'grid',
      'noDataValue',
      'mask',
      'regionMask',
      'parameters',
      'palette',
      'binCount',
      'lutSize',
      'output'
    ]);
    const props = Object.freeze({
      ...captured,
      output: captureConstructionFields(captured.output ?? {}, [
        'stretched',
        'colors',
        'lut',
        'lutColors',
        'histogram',
        'statistics',
        'validCount'
      ])
    });
    this.id = props.id ?? 'raster-stretch';
    const {id} = this;
    const {output} = props;
    const cellCount = validateRasterGrid(id, props.grid);
    for (const [name, size] of [
      ['width', props.grid.width],
      ['height', props.grid.height]
    ] as const) {
      validateCapacity(id, `grid ${name}`, size, 1, GPU_RASTER_STRETCH_MAXIMUM_EXTENT);
    }
    this.binCount = props.binCount ?? DEFAULT_BIN_COUNT;
    this.lutSize = props.lutSize ?? DEFAULT_LUT_SIZE;
    validateRasterAlgebraCount(
      id,
      'binCount',
      this.binCount,
      16,
      GPU_RASTER_STRETCH_MAXIMUM_HISTOGRAM_BIN_COUNT
    );
    validateRasterAlgebraCount(id, 'lutSize', this.lutSize, 2, 65536);
    validateRasterAlgebraNoData(id, props.noDataValue);
    validateRasterAlgebraInput(id, 'values', props.values, props.grid, cellCount);
    validateRasterAlgebraView(id, 'mask', props.mask, 'uint32', cellCount);
    validateRasterAlgebraView(id, 'regionMask', props.regionMask, 'uint32', cellCount);
    validateRasterAlgebraView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_RASTER_STRETCH_PARAMETER_LENGTH
    );
    if (!props.parameters) {
      throw new Error(`${id} needs parameters`);
    }
    validateRasterAlgebraView(id, 'palette', props.palette, 'uint32', 1);
    if (props.palette && props.palette.length > MAXIMUM_PALETTE_SIZE) {
      throw new Error(`${id} palette must hold at most ${MAXIMUM_PALETTE_SIZE} colors`);
    }
    validateRasterStretchOutputSelection(id, props);
    this.props = props;
    if ((output.colors || output.lutColors) && !props.palette) {
      throw new Error(`${id} output.colors and output.lutColors require palette`);
    }
    validateRasterAlgebraView(id, 'output.stretched', output.stretched, 'float32', cellCount);
    validateRasterAlgebraView(id, 'output.colors', output.colors, 'uint32', cellCount);
    validateRasterAlgebraView(id, 'output.lut', output.lut, 'float32', this.lutSize);
    validateRasterAlgebraView(id, 'output.lutColors', output.lutColors, 'uint32', this.lutSize);
    validateRasterAlgebraView(id, 'output.histogram', output.histogram, 'uint32', this.binCount);
    if (output.histogram && output.histogram.length !== this.binCount) {
      throw new Error(`${id} output.histogram must hold exactly binCount (${this.binCount}) rows`);
    }
    validateRasterAlgebraView(
      id,
      'output.statistics',
      output.statistics,
      'float32',
      GPU_RASTER_STRETCH_STATISTICS_LENGTH
    );
    validateRasterAlgebraView(id, 'output.validCount', output.validCount, 'uint32', 1);
    const palette = output.colors || output.lutColors ? props.palette : undefined;
    const rawValues = isRasterAlgebraBand(props.values) ? undefined : props.values;
    validateRasterFractionalWritableViews(
      id,
      output,
      [
        ...getRasterAlgebraInputBindingViews(props.values, cellCount),
        props.mask,
        props.regionMask,
        props.parameters,
        palette
      ],
      [
        {
          writes: [output.stretched, output.colors],
          reads: [rawValues, props.mask, props.parameters, output.colors ? palette : undefined]
        },
        {
          writes: [output.lut, output.lutColors],
          reads: [props.parameters, output.lutColors ? palette : undefined]
        },
        {writes: [output.statistics], reads: [props.parameters]},
        {writes: [output.validCount], reads: [props.parameters]},
        {
          writes: [output.histogram],
          reads: [rawValues, props.mask, props.regionMask, props.parameters]
        }
      ]
    );
  }

  /** Returns the reduction, histogram, scan, finalize, lookup-table and apply nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, binCount, lutSize} = this;
    const {output} = props;
    const {width, height} = props.grid;
    const cellCount = width * height;
    validateRasterAlgebraInputBindings(graph, id, [props.values], props.grid);
    const callerViews = [
      props.mask,
      props.regionMask,
      props.parameters,
      ...(output.colors || output.lutColors ? [props.palette] : []),
      ...Object.values(output)
    ];
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(callerViews.map((view, index) => [`view.${index}`, view]))
    );
    for (const view of callerViews)
      if (view)
        validateRasterFractionalBindingByteLength(
          graph.device,
          id,
          view.buffer.id,
          getViewBindingRange(view).size,
          'reduce the packed view length',
          view.buffer.byteLength
        );
    for (const [name, bytes] of [
      ['canonical band', isRasterAlgebraBand(props.values) ? cellCount * 4 : 0],
      ['histogram/CDF', binCount * 4],
      ['statistics state', 10 * 4],
      ['statistics keys', 4 * 4]
    ] as const)
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce grid dimensions or binCount'
      );
    validateRasterAlgebraGraph(id, graph, [
      ...getRasterAlgebraInputViews(props.values),
      props.mask,
      props.regionMask,
      props.parameters,
      output.colors || output.lutColors ? props.palette : undefined,
      output.stretched,
      output.colors,
      output.lut,
      output.lutColors,
      output.histogram,
      output.statistics,
      output.validCount
    ]);
    const source = getRasterAlgebraInputNodes(graph, `${id}-input`, props.values, props.grid);
    const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
    const keys = createTransientView(graph, `${id}-keys`, 'uint32', 4);
    // Rows 0 to 5: domain minimum and maximum, reserved, bin width, lo, hi; 6 and 7 reserved.
    // Counts stay in uint32 keys/CDF storage. Rows 8 and 9: first-bin count as two 16-bit halves (each
    // exact in float32), read by the equalization.
    const state = createTransientView(graph, `${id}-state`, 'float32', 10);
    const histogram =
      output.histogram ?? createTransientView(graph, `${id}-histogram`, 'uint32', binCount);
    const cdf = createTransientView(graph, `${id}-cdf`, 'uint32', binCount);
    const needsApply = Boolean(output.stretched || output.colors);
    const needsLut = Boolean(output.lut || output.lutColors);
    const needsPalette = Boolean(output.colors || output.lutColors);
    const paletteSize = needsPalette ? props.palette!.length : 0;
    // The histogram is privatized per workgroup whenever one copy fits in workgroup storage.
    const privatizeHistogram = binCount * 4 <= graph.device.limits.maxComputeWorkgroupStorageSize;
    const histogramCellsPerThread = clamp(Math.ceil(binCount / 32), 8, 64);

    const cellInputs: WGSLKernelBinding[] = [
      {name: 'values', view: source.values, type: 'f32', access: 'read'}
    ];
    if (props.mask) {
      cellInputs.push({name: 'validity', view: props.mask, type: 'u32', access: 'read'});
    }
    const statisticsInputs: WGSLKernelBinding[] = [...cellInputs];
    if (props.regionMask) {
      statisticsInputs.push({
        name: 'regionMask',
        view: props.regionMask,
        type: 'u32',
        access: 'read'
      });
    }
    const paramsBinding: WGSLKernelBinding = {
      name: 'params',
      view: props.parameters,
      type: 'f32',
      access: 'read'
    };
    const constants = `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const BIN_COUNT: u32 = ${binCount}u;
const LUT_SIZE: u32 = ${lutSize}u;
const PALETTE_SIZE: u32 = ${paletteSize}u;`;
    const valueWGSL = `${constants}
${getRasterAlgebraValueWGSL(isRasterAlgebraBand(props.values) ? undefined : props.noDataValue)}
fn readCellValue(index: u32, value: ptr<function, f32>) -> bool {
  let sample = values[valuesOffset + index];
  *value = sample;
  var isValid = !isNoDataValue(sample);
  ${props.mask ? 'isValid = isValid && validity[validityOffset + index] != 0u;' : ''}
  return isValid;
}`;
    const statisticsWGSL = `${valueWGSL}
${STRETCH_DOMAIN_WGSL}
// Statistics include cells inside the window, in the region mask, valid and finite.
fn readStatisticsValue(index: u32, value: ptr<function, f32>) -> bool {
  let column = index % WIDTH;
  let row = index / WIDTH;
  let column0 = min(u32(params[paramsOffset]), WIDTH);
  let row0 = min(u32(params[paramsOffset + 1u]), HEIGHT);
  let column1 = min(u32(params[paramsOffset + 2u]), WIDTH);
  let row1 = min(u32(params[paramsOffset + 3u]), HEIGHT);
  if (column < column0 || column >= column1 || row < row0 || row >= row1) {
    return false;
  }
  ${props.regionMask ? 'if (regionMask[regionMaskOffset + index] == 0u) { return false; }' : ''}
  var sample = 0.0;
  if (!readCellValue(index, &sample)) {
    return false;
  }
  *value = sample;
  return isFiniteValue(sample);
}`;

    // 1. Minimum and maximum keys plus the included-cell count. Not GPURasterStatistics: it has no
    // window or region mask, no explicit-domain bypass, and returns [0, 0] (not NaN) when empty.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-clear-keys`,
        operation: OPERATION,
        variant: 'clear-keys',
        bindings: [{name: 'keys', view: keys, type: 'u32', access: 'read_write'}],
        invocationCount: 1,
        body: `keys[keysOffset] = 0xffffffffu;
  keys[keysOffset + 1u] = 0u;
  keys[keysOffset + 2u] = 0u;
  keys[keysOffset + 3u] = 0u;`
      }),
      // One workgroup folds a tile of cells in registers, combines the tile in workgroup memory with
      // a tree, and issues three global atomics, instead of three same-address atomics per cell.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-reduce`,
        operation: OPERATION,
        variant: 'reduce',
        bindings: [
          ...statisticsInputs,
          paramsBinding,
          {name: 'keys', view: keys, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: Math.ceil(cellCount / REDUCE_CELLS_PER_THREAD),
        guardIndex: false,
        workgroupSize: STATISTICS_WORKGROUP_SIZE,
        declarations: `${statisticsWGSL}
const CELL_COUNT: u32 = ${cellCount}u;
const CELLS_PER_THREAD: u32 = ${REDUCE_CELLS_PER_THREAD}u;
var<workgroup> tileMinimum: array<u32, ${STATISTICS_WORKGROUP_SIZE}>;
var<workgroup> tileMaximum: array<u32, ${STATISTICS_WORKGROUP_SIZE}>;
var<workgroup> tileCount: array<u32, ${STATISTICS_WORKGROUP_SIZE}>;
${GET_ORDERED_KEY_WGSL}`,
        body: `var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  var includedCount = 0u;
  let tileStart = (index - localInvocationIndex) * CELLS_PER_THREAD;
  for (var step = 0u; step < CELLS_PER_THREAD; step++) {
    let cell = tileStart + step * ${STATISTICS_WORKGROUP_SIZE}u + localInvocationIndex;
    var value = 0.0;
    if (cell < CELL_COUNT) {
      if (readStatisticsValue(cell, &value)) {
        let key = getOrderedKey(value);
        minimumKey = min(minimumKey, key);
        maximumKey = max(maximumKey, key);
        includedCount++;
      }
    }
  }
  tileMinimum[localInvocationIndex] = minimumKey;
  tileMaximum[localInvocationIndex] = maximumKey;
  tileCount[localInvocationIndex] = includedCount;
  workgroupBarrier();
  for (var stride = ${STATISTICS_WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      tileMinimum[localInvocationIndex] = min(tileMinimum[localInvocationIndex], tileMinimum[localInvocationIndex + stride]);
      tileMaximum[localInvocationIndex] = max(tileMaximum[localInvocationIndex], tileMaximum[localInvocationIndex + stride]);
      tileCount[localInvocationIndex] = tileCount[localInvocationIndex] + tileCount[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && tileCount[0] > 0u) {
    atomicAdd(&keys[keysOffset + 2u], tileCount[0]);
    if (params[paramsOffset + 4u] == 0.0) {
      atomicMin(&keys[keysOffset], tileMinimum[0]);
      atomicMax(&keys[keysOffset + 1u], tileMaximum[0]);
    }
  }`
      }),
      // 2. Domain, bin scale and bin width.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-domain`,
        operation: OPERATION,
        variant: 'domain',
        bindings: [
          paramsBinding,
          {name: 'keys', view: keys, type: 'u32', access: 'read'},
          {name: 'state', view: state, type: 'f32', access: 'read_write'},
          ...(output.validCount
            ? [
                {
                  name: 'validCountOut',
                  view: output.validCount,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        invocationCount: 1,
        declarations: `const BIN_COUNT: u32 = ${binCount}u;
${DECODE_ORDERED_KEY_WGSL}
${STRETCH_DOMAIN_WGSL}`,
        body: `let count = keys[keysOffset + 2u];
  var domainMinimum = 0.0;
  var domainMaximum = 0.0;
  if (params[paramsOffset + 4u] != 0.0) {
    domainMinimum = params[paramsOffset + 5u];
    domainMaximum = params[paramsOffset + 6u];
  } else if (count > 0u) {
    domainMinimum = decodeOrderedKey(keys[keysOffset]);
    domainMaximum = decodeOrderedKey(keys[keysOffset + 1u]);
  }
  state[stateOffset] = domainMinimum;
  state[stateOffset + 1u] = domainMaximum;
  // Do not store the reciprocal bin scale: it can overflow for normal tiny domains.
  state[stateOffset + 2u] = 0.0;
  state[stateOffset + 3u] = getStretchDomainStep(domainMinimum, domainMaximum, f32(BIN_COUNT));
  state[stateOffset + 4u] = domainMinimum;
  state[stateOffset + 5u] = domainMaximum;
  state[stateOffset + 6u] = 0.0;
  state[stateOffset + 7u] = 0.0;
  ${output.validCount ? 'validCountOut[validCountOutOffset] = count;' : ''}`
      }),
      // 3. Histogram (cleared every encoding, transient buffers are not zero-initialised).
      // Not GPURasterHistogram: although it reads a raw band with validity, it has no per-frame
      // window and no region mask (this counts only cells inside the window and the mask), and its
      // boundary bins follow its own rounding rule, not the one this stretch defines.
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-histogram`,
        operation: OPERATION,
        view: histogram,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-histogram`,
        operation: OPERATION,
        variant: privatizeHistogram ? 'histogram-private' : 'histogram',
        bindings: [
          ...statisticsInputs,
          paramsBinding,
          {name: 'state', view: state, type: 'f32', access: 'read'},
          {name: 'histogram', view: histogram, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: privatizeHistogram
          ? Math.ceil(cellCount / histogramCellsPerThread)
          : cellCount,
        guardIndex: !privatizeHistogram,
        // The private-histogram strides and tile loop below assume this size.
        workgroupSize: privatizeHistogram ? STATISTICS_WORKGROUP_SIZE : undefined,
        declarations: privatizeHistogram
          ? `${statisticsWGSL}
const CELL_COUNT: u32 = ${cellCount}u;
const CELLS_PER_THREAD: u32 = ${histogramCellsPerThread}u;
var<workgroup> localHistogram: array<atomic<u32>, ${binCount}>;`
          : statisticsWGSL,
        // Privatized: a tile of cells fills a workgroup-memory histogram, which merges once per
        // non-empty bin. Same bin per cell, integer counts, so the result is identical.
        body: privatizeHistogram
          ? `for (var bin = localInvocationIndex; bin < BIN_COUNT; bin += ${STATISTICS_WORKGROUP_SIZE}u) {
    atomicStore(&localHistogram[bin], 0u);
  }
  workgroupBarrier();
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let tileStart = (index - localInvocationIndex) * CELLS_PER_THREAD;
  for (var step = 0u; step < CELLS_PER_THREAD; step++) {
    let cell = tileStart + step * ${STATISTICS_WORKGROUP_SIZE}u + localInvocationIndex;
    var value = 0.0;
    if (cell < CELL_COUNT) {
      if (readStatisticsValue(cell, &value) && value >= domainMinimum && value <= domainMaximum) {
        let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
        let bin = min(u32(position), BIN_COUNT - 1u);
        atomicAdd(&localHistogram[bin], 1u);
      }
    }
  }
  workgroupBarrier();
  for (var bin = localInvocationIndex; bin < BIN_COUNT; bin += ${STATISTICS_WORKGROUP_SIZE}u) {
    let partial = atomicLoad(&localHistogram[bin]);
    if (partial != 0u) {
      atomicAdd(&histogram[histogramOffset + bin], partial);
    }
  }`
          : `var value = 0.0;
  if (!readStatisticsValue(index, &value)) {
    return;
  }
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  if (value < domainMinimum || value > domainMaximum) {
    return;
  }
  let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
  let bin = min(u32(position), BIN_COUNT - 1u);
  atomicAdd(&histogram[histogramOffset + bin], 1u);`
      }),
      // 4. Cumulative distribution.
      ...new GPUScan({
        id: `${id}-cdf-scan`,
        input: histogram,
        output: cdf,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );

    // 5. Bounds and statistics.
    const finalizeBindings: WGSLKernelBinding[] = [
      paramsBinding,
      {name: 'state', view: state, type: 'f32', access: 'read_write'},
      {name: 'keys', view: keys, type: 'u32', access: 'read'},
      {name: 'cdf', view: cdf, type: 'u32', access: 'read'}
    ];
    if (output.statistics) {
      finalizeBindings.push({
        name: 'statisticsOut',
        view: output.statistics,
        type: 'f32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finalize`,
        operation: OPERATION,
        variant: 'finalize',
        bindings: finalizeBindings,
        invocationCount: 1,
        declarations: `${constants}
${STRETCH_DOMAIN_WGSL}
${getRasterAlgebraValueWGSL(undefined)}
// Smallest bin whose cumulative count exceeds rank. The last bin holds the total, so any rank
// below the total is found.
fn getRankBin(rank: u32) -> u32 {
  var low = 0u;
  var high = BIN_COUNT - 1u;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (cdf[cdfOffset + middle] > rank) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return low;
}
// The rank rule of the published GPURasterGlobalPercentile: the bin that holds order statistic
// floor((total - 1) * fraction), reported at its centre. With an automatic domain the fractions 0
// and 1 are the exact observed minimum and maximum. Needs total > 0.
fn getPercentileValue(fraction: f32, total: u32) -> f32 {
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let isAutomatic = params[paramsOffset + 4u] == 0.0;
  if (isAutomatic && fraction <= 0.0) {
    return domainMinimum;
  }
  if (isAutomatic && fraction >= 1.0) {
    return domainMaximum;
  }
  if (!(domainMaximum > domainMinimum)) {
    return domainMinimum;
  }
  let rank = min(u32(floor(f32(total - 1u) * fraction)), total - 1u);
  return getStretchDomainValue((f32(getRankBin(rank)) + 0.5) / f32(BIN_COUNT), domainMinimum, domainMaximum);
}`,
        body: `let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let validCount = keys[keysOffset + 2u];
  let total = cdf[cdfOffset + BIN_COUNT - 1u];
  let mode = u32(params[paramsOffset + 7u]);
  var lo = domainMinimum;
  var hi = domainMaximum;
  if (mode != 0u && total == 0u) {
    hi = lo;
  } else if (mode == 1u) {
    lo = getPercentileValue(params[paramsOffset + 8u], total);
    hi = getPercentileValue(params[paramsOffset + 9u], total);
  }
  // Cumulative count of the first occupied bin (rank 0 lives there); 0 without data.
  var firstCount = 0u;
  if (total > 0u) {
    firstCount = cdf[cdfOffset + getRankBin(0u)];
  }
  state[stateOffset + 4u] = lo;
  state[stateOffset + 5u] = hi;
  state[stateOffset + 6u] = 0.0;
  state[stateOffset + 8u] = f32(firstCount & 0xffffu);
  state[stateOffset + 9u] = f32(firstCount >> 16u);
  ${
    output.statistics
      ? `let isEmpty = params[paramsOffset + 4u] == 0.0 && validCount == 0u;
  let nan = getNaN();
  statisticsOut[statisticsOutOffset] = select(domainMinimum, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 1u] = select(domainMaximum, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 2u] = select(lo, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 3u] = select(hi, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 4u] = f32(validCount);
  statisticsOut[statisticsOutOffset + 5u] = select(state[stateOffset + 3u], nan, isEmpty);
  statisticsOut[statisticsOutOffset + 6u] = 0.0;
  statisticsOut[statisticsOutOffset + 7u] = 0.0;`
      : ''
  }`
      })
    );

    if (!needsApply && !needsLut) {
      return nodes;
    }
    const stretchWGSL = `${getStretchWGSL()}
${needsPalette ? getPaletteWGSL() : ''}`;
    const stretchInputs: WGSLKernelBinding[] = [
      paramsBinding,
      {name: 'state', view: state, type: 'f32', access: 'read'},
      {name: 'cdf', view: cdf, type: 'u32', access: 'read'}
    ];
    const paletteBinding: WGSLKernelBinding[] = needsPalette
      ? [{name: 'palette', view: props.palette!, type: 'u32', access: 'read'}]
      : [];

    // 6. Lookup table.
    if (needsLut) {
      const bindings = [...stretchInputs];
      if (output.lut) {
        bindings.push({name: 'lutOut', view: output.lut, type: 'f32', access: 'read_write'});
      }
      if (output.lutColors) {
        bindings.push({
          name: 'lutColorsOut',
          view: output.lutColors,
          type: 'u32',
          access: 'read_write'
        });
      }
      bindings.push(...paletteBinding);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-lut`,
          operation: OPERATION,
          variant: 'lut',
          bindings,
          invocationCount: lutSize,
          declarations: `${constants}
${stretchWGSL}`,
          body: `let lo = state[stateOffset + 4u];
  let hi = state[stateOffset + 5u];
  let value = getStretchDomainValue((f32(index) + 0.5) / f32(LUT_SIZE), lo, hi);
  let t = getStretchedValue(value);
  ${output.lut ? 'lutOut[lutOutOffset + index] = t;' : ''}
  ${output.lutColors ? 'lutColorsOut[lutColorsOutOffset + index] = getPaletteColor(t);' : ''}`
        })
      );
    }

    // 7. Apply to every cell.
    if (needsApply) {
      const bindings = [...cellInputs, ...stretchInputs];
      if (output.stretched) {
        bindings.push({
          name: 'stretchedOut',
          view: output.stretched,
          type: 'f32',
          access: 'read_write'
        });
      }
      if (output.colors) {
        bindings.push({name: 'colorsOut', view: output.colors, type: 'u32', access: 'read_write'});
      }
      bindings.push(...paletteBinding);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-apply`,
          operation: OPERATION,
          variant: 'apply',
          bindings,
          invocationCount: cellCount,
          declarations: `${valueWGSL}
${stretchWGSL}`,
          body: `var value = 0.0;
  if (!readCellValue(index, &value)) {
    ${output.stretched ? 'stretchedOut[stretchedOutOffset + index] = getNaN();' : ''}
    ${output.colors ? 'colorsOut[colorsOutOffset + index] = 0u;' : ''}
    return;
  }
  let t = getStretchedValue(value);
  ${output.stretched ? 'stretchedOut[stretchedOutOffset + index] = t;' : ''}
  ${output.colors ? 'colorsOut[colorsOutOffset + index] = getPaletteColor(t);' : ''}`
        })
      );
    }
    return nodes;
  }
}

/** WGSL `getStretchedValue(value)`: mode, gamma and sigmoid over `params`, `state` and `cdf`. */
function getStretchWGSL(): string {
  return /* wgsl */ `
${STRETCH_DOMAIN_WGSL}
fn applyCurve(unit: f32) -> f32 {
  var t = unit;
  let gamma = params[paramsOffset + 10u];
  if (gamma != 1.0 && t > 0.0 && t < 1.0) {
    t = pow(t, 1.0 / gamma);
  }
  let contrast = params[paramsOffset + 11u];
  if (contrast > 0.0) {
    let midpoint = params[paramsOffset + 12u];
    let lowEnd = 1.0 / (1.0 + exp(contrast * midpoint));
    let highEnd = 1.0 / (1.0 + exp(contrast * (midpoint - 1.0)));
    let denominator = highEnd - lowEnd;
    if (denominator > 0.0) {
      t = (1.0 / (1.0 + exp(contrast * (midpoint - t))) - lowEnd) / denominator;
    }
    t = clamp(t, 0.0, 1.0);
  }
  return t;
}

fn getStretchedValue(value: f32) -> f32 {
  let lo = state[stateOffset + 4u];
  let hi = state[stateOffset + 5u];
  if (hi <= lo) {
    return select(select(0.5, 1.0, value > hi), 0.0, value < lo);
  }
  var unit = 0.0;
  if (u32(params[paramsOffset + 7u]) == 2u) {
    // The rule of the published GPURasterContrast (and OpenCV equalizeHist):
    // (cdf[bin] - cdfFirst) / (total - cdfFirst), where cdfFirst is the cumulative count of the
    // first occupied bin. It depends only on ranks, so three equally frequent values map to 0,
    // 0.5 and 1. When every counted cell is in one bin the mapping is the linear one.
    let domainMinimum = state[stateOffset];
    let domainMaximum = state[stateOffset + 1u];
    let total = cdf[cdfOffset + BIN_COUNT - 1u];
    let firstCount = u32(state[stateOffset + 8u]) | (u32(state[stateOffset + 9u]) << 16u);
    let cumulativeWidth = total - min(total, firstCount);
    if (cumulativeWidth > 0u) {
      // The bin the histogram counted this value in; values outside the domain use an end bin.
      let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
      let cumulative = cdf[cdfOffset + min(u32(position), BIN_COUNT - 1u)];
      unit = f32(cumulative - min(cumulative, firstCount)) / f32(cumulativeWidth);
    } else {
      unit = getStretchDomainFraction(value, domainMinimum, domainMaximum);
    }
  } else {
    unit = getStretchDomainFraction(value, lo, hi);
  }
  return applyCurve(unit);
}`;
}

/** WGSL `getPaletteColor(t)`: nearest or linear lookup into the packed rgba8 `palette`. */
function getPaletteWGSL(): string {
  return /* wgsl */ `
fn unpackColor(color: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(color & 255u),
    f32((color >> 8u) & 255u),
    f32((color >> 16u) & 255u),
    f32((color >> 24u) & 255u)
  );
}

fn getPaletteColor(t: f32) -> u32 {
  if (params[paramsOffset + 13u] == 0.0 || PALETTE_SIZE == 1u) {
    let index = min(u32(t * f32(PALETTE_SIZE)), PALETTE_SIZE - 1u);
    return palette[paletteOffset + index];
  }
  let position = t * f32(PALETTE_SIZE - 1u);
  let lower = min(u32(position), PALETTE_SIZE - 2u);
  let fraction = position - f32(lower);
  let first = unpackColor(palette[paletteOffset + lower]);
  let second = unpackColor(palette[paletteOffset + lower + 1u]);
  let channels = vec4<u32>(clamp(floor(mix(first, second, fraction) + 0.5), vec4<f32>(0.0), vec4<f32>(255.0)));
  return channels.x | (channels.y << 8u) | (channels.z << 16u) | (channels.w << 24u);
}`;
}
