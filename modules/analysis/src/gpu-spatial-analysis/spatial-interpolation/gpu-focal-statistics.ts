// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

import {snapshotInterpolationConstructionProps} from './interpolation-construction-snapshot';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';

import {
  validateInterpolationOutputsDisjointFromInputs,
  validateInterpolationOutputPasses
} from './interpolation-view-validation';

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateFiniteNumber,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../../raster-analysis/raster-band-utils';
import type {GPURasterHaloStage, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {FOCAL_OVERFLOW_WGSL} from './focal-overflow-wgsl';
import {GPU_FOCAL_STATISTICS_PARAMETER_LENGTH} from './spatial-interpolation-parameters';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

const OPERATION = 'GPUFocalStatistics';
/** Largest compile-time window radius: a `(2 * 64 + 1)^2` window is 16,641 reads per cell. */
const MAXIMUM_FOCAL_RADIUS = 64;

/**
 * Caller-owned row-major outputs of {@link GPUFocalStatistics}, each at least
 * `grid.width * grid.height` rows. Provide any non-empty subset. Float outputs are NaN for nodata cells.
 */
type FocalStatisticsOutputPorts = {
  /** Mean of valid window cells. */
  mean?: GraphDataView<'float32'>;
  /** Sum of valid window cells, with exact replay when an addition would exceed float32 range. */
  sum?: GraphDataView<'float32'>;
  /** Minimum of valid window cells. */
  min?: GraphDataView<'float32'>;
  /** Maximum of valid window cells. */
  max?: GraphDataView<'float32'>;
  /** `max - min` of valid window cells. */
  range?: GraphDataView<'float32'>;
  /** Population standard deviation, `sqrt(sum((x - mean)^2) / n)`, from a centered second pass. */
  standardDeviation?: GraphDataView<'float32'>;
  /** Number of valid window cells, written for every cell (also nodata ones). */
  counts?: GraphDataView<'uint32'>;
};

/** At least one terminal statistic (including counts alone) must be selected. */
export type GPUFocalStatisticsOutput = FocalStatisticsOutputPorts &
  {
    [Port in keyof FocalStatisticsOutputPorts]-?: Required<Pick<FocalStatisticsOutputPorts, Port>>;
  }[keyof FocalStatisticsOutputPorts];

/**
 * Properties for {@link GPUFocalStatistics}.
 *
 * Per-frame (no recompile): the contents of `parameters` (radius, shape, minimum count, center
 * nodata policy) and of the input raster. Topology: the `grid` size, `maximumRadius`,
 * `noDataValue`, whether `validity` is present, and which outputs are present.
 */
export type GPUFocalStatisticsProps = {
  /** Prefix for generated node IDs. Defaults to `'focal-statistics'`. */
  id?: string;
  /**
   * Packed row-major float32 raster, at least `grid.width * grid.height` rows. Non-finite cells
   * (NaN or an infinity) are nodata.
   */
  values: GraphDataView<'float32'>;
  /** Optional row-major `uint32` validity; zero marks a nodata cell. */
  validity?: GraphDataView<'uint32'>;
  /** Optional finite nodata sentinel compared exactly against cell values. */
  noDataValue?: number;
  /**
   * Raster grid: its width and height size the kernels and define the row-major layout. The
   * statistics work on cell offsets only, so any affine is accepted.
   */
  grid: GPURasterMetadata;
  /**
   * Compile-time cap on the per-frame radius, an integer in `[0, 64]`. The per-frame radius is
   * clamped to it, which bounds the worst-case cost at `(2 * maximumRadius + 1)^2` reads per cell.
   */
  maximumRadius: number;
  /** Per-frame float32 view of at least 4 values written with `getGPUFocalStatisticsParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned outputs. */
  output: GPUFocalStatisticsOutput;
};

/**
 * Computes moving-window statistics over a float32 raster: mean, sum, min, max, range, population
 * standard deviation, and the count of valid cells.
 *
 * Direct gather: one invocation per output cell visits the window in fixed row-major order, so
 * every result is deterministic and no atomics are used. Window cells outside the raster and
 * nodata cells (NaN or an infinity, the `noDataValue` sentinel, or zero `validity`) are skipped, so edge windows
 * are clipped like ArcGIS `FocalStatistics` and GRASS `r.neighbors`. A cell is nodata when fewer
 * than `max(minimumCount, 1)` window cells are valid, or when its own value is nodata and
 * `propagateCenterNoData` is set. Standard deviation subtracts the window mean in a second pass
 * over the window instead of using `E[x^2] - E[x]^2`.
 * Before adding two values whose exact total would exceed the finite float32 range, the kernel
 * switches to exact integer replay. The sum and mean round independently to float32, so the mean
 * can remain finite when the sum rounds to infinity. Replay uses scaled population deviations
 * and preserves subnormal sum and mean words at publication. Subnormal inputs and ordinary
 * subnormal results are subject to the GPU's float32 handling. On windows without sum replay,
 * the deviation-only overflow fallback still depends on the GPU's handling of overflowing
 * float32 operations.
 *
 * Moments (sum, mean, standard deviation, count) and extremes (min, max, range) are separate
 * kernels; each is scheduled only when one of its outputs is requested.
 *
 * `requiredHalo` is `maximumRadius`, the compile-time cap on the per-frame radius, so it bounds
 * every window the kernel can read.
 */
export class GPUFocalStatistics implements GPUCommandNodeProducer, GPURasterHaloStage {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUFocalStatisticsProps;
  /** Receptive field in pixels (`GPURasterHaloStage` contract): the largest window radius. */
  readonly requiredHalo: number;
  /** `grid.width * grid.height`. */
  readonly cellCount: number;

  constructor(props: GPUFocalStatisticsProps) {
    this.id = props.id ?? 'focal-statistics';
    this.props = props = snapshotInterpolationConstructionProps(
      props,
      ['grid', 'id', 'maximumRadius', 'noDataValue', 'output', 'parameters', 'validity', 'values'],
      ['mean', 'sum', 'min', 'max', 'range', 'standardDeviation', 'counts']
    );
    const {id} = this;
    this.cellCount = validateRasterGrid(id, props.grid);
    validateCapacity(id, 'maximumRadius', props.maximumRadius, 0, MAXIMUM_FOCAL_RADIUS);
    this.requiredHalo = props.maximumRadius;
    validateRequirement(
      id,
      !(props.noDataValue !== undefined && !Number.isFinite(props.noDataValue)),
      `noDataValue must be finite (NaN cells are always nodata)`
    );
    const {output} = props;
    const outputs = getOutputEntries(output);
    validateRequirement(id, !(outputs.length === 0), `needs at least one output`);
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    validateRequirement(
      id,
      !(props.values.length < this.cellCount),
      `values must hold grid.width * grid.height rows`
    );
    if (props.validity) {
      validateSinglePackedView(props.validity, ['uint32'], `${id} validity`);
      validateRequirement(
        id,
        !(props.validity.length < this.cellCount),
        `validity must hold grid.width * grid.height rows`
      );
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      !(props.parameters.length < GPU_FOCAL_STATISTICS_PARAMETER_LENGTH),
      `parameters must hold ${GPU_FOCAL_STATISTICS_PARAMETER_LENGTH} float32 values`
    );
    for (const [name, view] of outputs) {
      if (name === 'counts') {
        validateSinglePackedView(view, ['uint32'], `${id} output.counts`);
      } else {
        validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      }
      validateRequirement(
        id,
        !(view.length < this.cellCount),
        `output.${name} must hold grid.width * grid.height rows`
      );
    }
    if (props.noDataValue !== undefined) validateFiniteNumber(id, 'noDataValue', props.noDataValue);
    validateInterpolationOutputPasses(id, output, [
      {
        write: {
          mean: output.mean,
          sum: output.sum,
          standardDeviation: output.standardDeviation,
          counts: output.counts
        }
      },
      {write: {min: output.min, max: output.max, range: output.range}}
    ]);
    validateInterpolationOutputsDisjointFromInputs(
      id,
      outputs.map(([, view]) => view),
      [props.values, props.validity, props.parameters]
    );
  }

  /** Returns the moments kernel and the extremes kernel, each only when one of its outputs is set. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {output} = props;
    validateGraphChunkBindingRanges(graph, id, {
      values: props.values,
      validity: props.validity,
      parameters: props.parameters,
      ...output
    });
    const inputs: WGSLKernelBinding[] = [
      {name: 'raster', view: props.values, type: 'f32', access: 'read'},
      ...(props.validity
        ? [
            {
              name: 'validity',
              view: props.validity,
              type: 'u32',
              access: 'read'
            } as const
          ]
        : []),
      {name: 'params', view: props.parameters, type: 'f32', access: 'read'}
    ];
    const declarations = `const WIDTH: u32 = ${props.grid.width}u;
const HEIGHT: u32 = ${props.grid.height}u;
const MAXIMUM_RADIUS: i32 = ${props.maximumRadius};
${getValidityWGSL(Boolean(props.validity), props.noDataValue)}`;
    const nodes: GPUCommandNode<Parameters>[] = [];
    const write = (
      name: string,
      view: GraphDataView | undefined,
      type: 'f32' | 'u32' = 'f32'
    ): WGSLKernelBinding[] => (view ? [{name, view, type, access: 'read_write'}] : []);

    if (output.sum || output.mean || output.standardDeviation || output.counts) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-moments`,
          operation: OPERATION,
          variant: 'moments',
          bindings: [
            ...inputs,
            // These views still contain float32 words. Publish replay bits without a float
            // conversion, which could flush subnormal results to zero.
            ...write('sumOut', output.sum, 'u32'),
            ...write('meanOut', output.mean, 'u32'),
            ...write('deviationOut', output.standardDeviation),
            ...write('countOut', output.counts, 'u32')
          ],
          invocationCount: cellCount,
          workgroupSize: 64,
          declarations: `${declarations}
${FOCAL_OVERFLOW_WGSL}
${FOCAL_MOMENT_SCALE_WGSL}`,
          body: `${WINDOW_SETUP_WGSL}
  var count = 0u;
  var sum = 0.0;
  var needsSumReplay = false;
  ${forEachWindowCell(`count += 1u;
      if (!needsSumReplay) {
        needsSumReplay = exceedsFocalSumRange(sum, value);
        if (!needsSumReplay) {
          sum += value;
        }
      }`)}
  let isDefined = count >= minimumCount && (!propagateCenterNoData || centerValid);
  let nan = getNaN();
  let divisor = f32(max(count, 1u));
  var mean = 0.0;
  var sumWord = 0u;
  var meanWord = 0u;
  if (isDefined && needsSumReplay) {
    var accumulator: FocalSumWords;
    ${forEachWindowCell('accumulateFocalValue(&accumulator, value);')}
    let sign = makeFocalSumMagnitude(&accumulator);
    sumWord = roundFocalSumBits(&accumulator, sign, 0u, 1u);
    // Divide the exact sum before rounding the mean. isDefined implies count >= 1.
    let remainder = divideFocalSumMagnitude(&accumulator, count);
    meanWord = roundFocalSumBits(&accumulator, sign, remainder, count);
    mean = bitcast<f32>(meanWord);
  } else {
    mean = sum / divisor;
    sumWord = bitcast<u32>(sum);
    meanWord = bitcast<u32>(mean);
  }
  ${output.sum ? 'sumOut[sumOutOffset + index] = select(0x7fc00000u, sumWord, isDefined);' : ''}
  ${output.mean ? 'meanOut[meanOutOffset + index] = select(0x7fc00000u, meanWord, isDefined);' : ''}
  ${output.counts ? 'countOut[countOutOffset + index] = count;' : ''}
  ${
    output.standardDeviation
      ? `var squaredDeviationSum = 0.0;
  var scaledDownDeviation = needsSumReplay;
  var scaledUpDeviation = false;
  if (isDefined) {
    if (!scaledDownDeviation) {
      var hasDeviation = false;
      ${forEachWindowCell(`let deviation = value - mean;
      hasDeviation = hasDeviation || (bitcast<u32>(deviation) & 0x7fffffffu) != 0u;
      squaredDeviationSum += deviation * deviation;`)}
      scaledDownDeviation = !isFiniteValue(squaredDeviationSum);
      // Division can underflow even when the sum of squares is normal.
      scaledUpDeviation = hasDeviation && squaredDeviationSum / divisor < 1.1754943508222875e-38;
    }
    if (scaledDownDeviation) {
      let scaledMean = scaleFocalValue(mean);
      squaredDeviationSum = 0.0;
      ${forEachWindowCell('let deviation = scaleFocalValue(value) - scaledMean;\n      squaredDeviationSum += deviation * deviation;')}
    } else if (scaledUpDeviation) {
      squaredDeviationSum = 0.0;
      ${forEachWindowCell('let deviation = scaleUpFocalDeviation(value - mean);\n      squaredDeviationSum += deviation * deviation;')}
    }
  }
  let deviation = sqrt(squaredDeviationSum / divisor);
  let publishedDeviation = select(
    restoreFocalMoment(deviation, scaledDownDeviation),
    deviation * FOCAL_SMALL_DEVIATION_UNITS,
    scaledUpDeviation
  );
  deviationOut[deviationOutOffset + index] = select(nan, publishedDeviation, isDefined);`
      : ''
  }`
        })
      );
    }

    if (output.min || output.max || output.range) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-extremes`,
          operation: OPERATION,
          variant: 'extremes',
          bindings: [
            ...inputs,
            ...write('minOut', output.min),
            ...write('maxOut', output.max),
            ...write('rangeOut', output.range)
          ],
          invocationCount: cellCount,
          workgroupSize: 64,
          declarations,
          body: `${WINDOW_SETUP_WGSL}
  var count = 0u;
  var minimum = 0.0;
  var maximum = 0.0;
  ${forEachWindowCell(`if (count == 0u) {
        minimum = value;
        maximum = value;
      } else {
        minimum = min(minimum, value);
        maximum = max(maximum, value);
      }
      count += 1u;`)}
  let isDefined = count >= minimumCount && (!propagateCenterNoData || centerValid);
  let nan = getNaN();
  ${output.min ? 'minOut[minOutOffset + index] = select(nan, minimum, isDefined);' : ''}
  ${output.max ? 'maxOut[maxOutOffset + index] = select(nan, maximum, isDefined);' : ''}
  ${output.range ? 'rangeOut[rangeOutOffset + index] = select(nan, maximum - minimum, isDefined);' : ''}`
        })
      );
    }
    return nodes;
  }
}

function getOutputEntries(
  output: GPUFocalStatisticsOutput
): (readonly [keyof GPUFocalStatisticsOutput, GraphDataView])[] {
  return (['mean', 'sum', 'min', 'max', 'range', 'standardDeviation', 'counts'] as const).flatMap(
    name => {
      const view = output[name];
      return view ? [[name, view as GraphDataView] as const] : [];
    }
  );
}

function getValidityWGSL(hasValidity: boolean, noDataValue: number | undefined): string {
  return /* wgsl */ `
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn readCell(cell: u32, value: ptr<function, f32>) -> bool {
  let sample = raster[rasterOffset + cell];
  *value = sample;
  // Compare bits: every non-finite sample (NaN or an infinity) is nodata, the published band rule.
  var isValid = isFiniteValue(sample);
  ${noDataValue !== undefined ? `isValid = isValid && sample != ${getWGSLFloatLiteral(noDataValue)};` : ''}
  ${hasValidity ? 'isValid = isValid && validity[validityOffset + cell] != 0u;' : ''}
  return isValid;
}`;
}

/** Reads per-frame parameters and the center cell; defines the clamped window radius. */
const WINDOW_SETUP_WGSL = /* wgsl */ `let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  let radiusValue = params[paramsOffset];
  let isCircle = params[paramsOffset + 1u] == 1.0;
  let minimumCountValue = params[paramsOffset + 2u];
  let propagateCenterNoData = params[paramsOffset + 3u] != 0.0;
  let minimumCount = max(u32(clamp(select(1.0, minimumCountValue, isFiniteValue(minimumCountValue)), 0.0, 4294967040.0)), 1u);
  // NaN or negative radii give an empty window.
  let hasWindow = radiusValue >= 0.0;
  let radius = min(select(0.0, radiusValue, hasWindow), f32(MAXIMUM_RADIUS));
  let windowRadius = select(-1, i32(floor(radius)), hasWindow);
  let radiusSquared = radius * radius;
  var centerValue = 0.0;
  let centerValid = readCell(index, &centerValue);`;

// Scaling by 2^-74 puts even the largest finite float below 2^54, leaving
// room for a sum of squared differences across the maximum window.
const FOCAL_MOMENT_SCALE_WGSL = /* wgsl */ `
const FOCAL_MOMENT_UNITS: f32 = ${getWGSLFloatLiteral(2 ** 74)};
const FOCAL_MOMENT_SCALE: f32 = 1.0 / FOCAL_MOMENT_UNITS;
const FOCAL_SCALED_MAXIMUM: f32 = 3.4028234663852886e38 * FOCAL_MOMENT_SCALE;
const FOCAL_SMALL_DEVIATION_UNITS: f32 = ${getWGSLFloatLiteral(2 ** -96)};

fn scaleFocalValue(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  // Edit normal exponents so fast math cannot move the scale past an overflowing subtraction.
  if (exponent > 74u) { return bitcast<f32>(bits - (74u << 23u)); }
  return value * FOCAL_MOMENT_SCALE;
}

fn scaleUpFocalDeviation(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  // Raising the exponent by 96 makes the square normal even for a subnormal deviation.
  // A subnormal variance bounds every scaled deviation well below the overflow limit.
  if ((bits & 0x7f800000u) == 0u) {
    let sign = select(1.0, -1.0, (bits & 0x80000000u) != 0u);
    return sign * f32(bits & 0x7fffffu) * ${getWGSLFloatLiteral(2 ** -53)};
  }
  return bitcast<f32>(bits + (96u << 23u));
}

fn restoreFocalMoment(value: f32, scaled: bool) -> f32 {
  if (scaled) {
    // The population deviation is bounded by the maximum finite magnitude.
    // Clamp in scaled units so rounding near that bound cannot overflow on restoration.
    return clamp(value, -FOCAL_SCALED_MAXIMUM, FOCAL_SCALED_MAXIMUM) * FOCAL_MOMENT_UNITS;
  }
  return value;
}`;

/** Visits valid window cells in row-major order, binding `value` for `statement`. */
function forEachWindowCell(statement: string): string {
  return `for (var dy = -windowRadius; dy <= windowRadius; dy++) {
    let sampleRow = row + dy;
    if (sampleRow < 0 || sampleRow >= i32(HEIGHT)) {
      continue;
    }
    for (var dx = -windowRadius; dx <= windowRadius; dx++) {
      let sampleColumn = column + dx;
      if (sampleColumn < 0 || sampleColumn >= i32(WIDTH)) {
        continue;
      }
      if (isCircle && f32(dx * dx + dy * dy) > radiusSquared) {
        continue;
      }
      var value = 0.0;
      if (!readCell(u32(sampleRow) * WIDTH + u32(sampleColumn), &value)) {
        continue;
      }
      ${statement}
    }
  }`;
}
