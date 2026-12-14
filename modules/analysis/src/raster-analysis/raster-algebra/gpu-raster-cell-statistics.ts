// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureContributorProps} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../raster-band-utils';
import {
  captureRasterAlgebraStack,
  validateRasterAlgebraInputBindings
} from './raster-algebra-input';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCommandNodeBudget,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterAlgebraStackNodeCount,
  getRasterAlgebraStackNodes,
  getRasterAlgebraStackViews,
  getNamedRasterAlgebraStackViews,
  isRasterAlgebraBandStack,
  validateRasterAlgebraStack
} from './raster-algebra-stack-input';
import {GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH} from './local-operations-parameters';
import type {RasterAlgebraAtLeastOne} from './raster-algebra-output';
import {
  getRasterAlgebraValueWGSL,
  validateRasterAlgebraAliasing,
  validateRasterAlgebraCount,
  validateRasterAlgebraGraph,
  validateRasterAlgebraNoData,
  validateRasterAlgebraView
} from './raster-algebra-utils';

const OPERATION = 'GPURasterCellStatistics';
/** Largest stack depth: the frequency kernel is `O(layerCount^2)` per cell. */
const MAXIMUM_LAYER_COUNT = 64;
/** At most one kernel for each metric group: moments, extremes and frequencies. */
const MAXIMUM_ANALYSIS_NODE_COUNT = 3;

/**
 * Caller-owned outputs of {@link GPURasterCellStatistics}, each at least `cellCount` rows. Provide
 * any non-empty subset. Float outputs are NaN where the cell is nodata.
 */
export type GPURasterCellStatisticsOutput = RasterAlgebraAtLeastOne<{
  /** Smallest valid layer value. */
  minimum?: GraphDataView<'float32'>;
  /** Largest valid layer value. */
  maximum?: GraphDataView<'float32'>;
  /** `maximum - minimum`. */
  range?: GraphDataView<'float32'>;
  /** Sum of valid layer values in layer order. */
  sum?: GraphDataView<'float32'>;
  /** `sum / validCount`. */
  mean?: GraphDataView<'float32'>;
  /**
   * Population standard deviation, `sqrt(sum (v - mean)^2 / n)` (divisor `n`), from a centred
   * second pass. `GPURasterZonalStatistics` divides by `n - 1`.
   */
  standardDeviation?: GraphDataView<'float32'>;
  /** Most frequent valid value (exact f32 equality); ties pick the smallest value. */
  majority?: GraphDataView<'float32'>;
  /** Least frequent valid value; ties pick the smallest value. */
  minority?: GraphDataView<'float32'>;
  /** Number of distinct valid values (0 where the cell is nodata). */
  variety?: GraphDataView<'uint32'>;
  /** Number of valid layers, written for every cell (0 where `mask` is zero). */
  validCount?: GraphDataView<'uint32'>;
}>;

/**
 * Properties for {@link GPURasterCellStatistics}.
 *
 * Per-frame (no recompile): stack contents and `parameters` (nodata policy, minimum valid count).
 * Topology: `layerCount`, `cellCount`, `noDataValue`, grid shape, band metadata and which outputs exist.
 */
export type GPURasterCellStatisticsProps = {
  /** Prefix for generated node IDs. Defaults to `'raster-cell-statistics'`. */
  id?: string;
  /** Ordered published bands, or a legacy band-sequential float32 view with cellCount rows per layer. */
  stack: GraphDataView<'float32'> | readonly GPURasterBand[];
  /** Shared complete grid, required for bands; its cell count must equal cellCount. */
  grid?: GPURasterMetadata;
  /** Layer count in `[1, 64]`. */
  layerCount: number;
  /** Cells per layer. */
  cellCount: number;
  /** Optional finite sentinel for the legacy stack only; bands use their own native nodata. */
  noDataValue?: number;
  /**
   * Optional input row filter (`uint32`, at least `cellCount` rows): nonzero keeps the cell, zero
   * marks the whole cell no-data across all layers (float outputs NaN, `variety` and `validCount` 0).
   */
  mask?: GraphDataView<'uint32'>;
  /** Per-frame float32 view written with `getGPURasterCellStatisticsParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned outputs. */
  output: GPURasterCellStatisticsOutput;
};

/**
 * Local (per-cell) statistics across a stack of rasters, like ArcGIS "Cell Statistics" or GDAL
 * `gdal_calc` reductions: minimum, maximum, range, sum, mean, standard deviation, majority,
 * minority, variety, and valid count.
 *
 * Standard deviation divisor: `n`, the population form of ArcGIS Cell Statistics (`numpy.std` with
 * `ddof=0`). Two layers with values 1 and 3 give 1. `GPURasterZonalStatistics` uses the sample form
 * (`n - 1`), which gives 1.414 for the same two values; published luma.gl raster statistics state
 * no divisor, so each class keeps and documents its own.
 *
 * Each cell is one invocation that reads its layers in fixed order, so every output is
 * deterministic and no atomics are used. Moments, extremes, and frequencies are separate kernels,
 * each scheduled only when one of its outputs is requested. Frequencies compare every pair of
 * layers (`O(layerCount^2)` per cell, at most 64 layers) with exact f32 equality, so `-0` and `+0`
 * count as one value.
 * Band inputs are calibrated to float32 before categorical equality. Integer categories must
 * be exactly representable in float32: all integers in [-16777216, 16777216] are exact, while
 * adjacent integers outside that range can merge. Native integer nearest warp labels do not
 * make this categorical stack route exact for such values.
 */
export class GPURasterCellStatistics implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Upper bound including published band conversion and packing nodes. */
  readonly estimatedCommandNodeCount: number;
  /** Validated properties. */
  readonly props: GPURasterCellStatisticsProps;

  constructor(inputProps: GPURasterCellStatisticsProps) {
    const {id, props} = captureContributorProps(inputProps, 'raster-cell-statistics', {
      stack: captureRasterAlgebraStack,
      grid: snapshotRasterGrid,
      layerCount: true,
      cellCount: true,
      noDataValue: true,
      mask: true,
      parameters: true,
      output: {
        mean: true,
        minimum: true,
        maximum: true,
        range: true,
        sum: true,
        standardDeviation: true,
        majority: true,
        minority: true,
        variety: true,
        validCount: true
      }
    });
    this.id = id;
    this.props = props;
    const {layerCount, cellCount, output} = props;
    validateRasterAlgebraCount(id, 'layerCount', layerCount, 1, MAXIMUM_LAYER_COUNT);
    validateRasterAlgebraCount(id, 'cellCount', cellCount, 0, 0xffffffff);
    if (layerCount * cellCount > 0xffffffff) {
      throw new Error(`${id} layerCount * cellCount must fit in uint32`);
    }
    validateRasterAlgebraNoData(id, props.noDataValue);
    validateRasterAlgebraStack(id, props.stack, props.grid, layerCount, cellCount);
    this.estimatedCommandNodeCount =
      MAXIMUM_ANALYSIS_NODE_COUNT + getRasterAlgebraStackNodeCount(props.stack);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRasterAlgebraView(id, 'mask', props.mask, 'uint32', cellCount);
    validateRasterAlgebraView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH
    );
    const outputs = getOutputEntries(output);
    if (outputs.length === 0) {
      throw new Error(`${id} needs at least one output`);
    }
    for (const [name, view] of outputs) {
      validateRasterAlgebraView(
        id,
        `output.${name}`,
        view,
        name === 'validCount' || name === 'variety' ? 'uint32' : 'float32',
        cellCount
      );
    }
    validateRasterAlgebraAliasing(
      id,
      Object.fromEntries(outputs.map(([name, view]) => [`output.${name}`, view])),
      {
        ...getNamedRasterAlgebraStackViews(props.stack),
        mask: props.mask,
        parameters: props.parameters
      }
    );
  }

  /** Converts band inputs, then returns up to three metric kernels. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    validateRasterAlgebraInputBindings(
      graph,
      this.id,
      isRasterAlgebraBandStack(storageProps.stack) ? storageProps.stack : [storageProps.stack],
      storageProps.grid
    );
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        storageProps.mask,
        storageProps.parameters,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {
        'packed band stack': isRasterAlgebraBandStack(storageProps.stack)
          ? storageProps.layerCount * storageProps.cellCount * 4
          : 0
      }
    );

    const {id, props} = this;
    const {output, layerCount, cellCount} = props;
    validateRasterAlgebraGraph(id, graph, [
      ...getRasterAlgebraStackViews(props.stack),
      props.mask,
      props.parameters,
      ...getOutputEntries(output).map(([, view]) => view)
    ]);
    const source = getRasterAlgebraStackNodes(graph, id, props.stack, props.grid, cellCount);
    const inputs: WGSLKernelBinding[] = [
      {name: 'stack', view: source.values, type: 'f32', access: 'read'},
      ...(props.mask
        ? [{name: 'mask', view: props.mask, type: 'u32', access: 'read'} as const]
        : []),
      {name: 'params', view: props.parameters, type: 'f32', access: 'read'}
    ];
    const write = (
      name: string,
      view: GraphDataView | undefined,
      type: 'f32' | 'u32' = 'f32'
    ): WGSLKernelBinding[] => (view ? [{name, view, type, access: 'read_write'}] : []);
    const declarations = `const LAYER_COUNT: u32 = ${layerCount}u;
const CELL_COUNT: u32 = ${cellCount}u;
${getRasterAlgebraValueWGSL(isRasterAlgebraBandStack(props.stack) ? undefined : props.noDataValue)}
fn readLayer(layer: u32, cell: u32, value: ptr<function, f32>) -> bool {
  let sample = stack[stackOffset + layer * CELL_COUNT + cell];
  *value = sample;
  return !isNoDataValue(sample);
}`;
    // Valid-layer counting rides along with each kernel's own layer sweep, so every kernel reads
    // the stack once (moments twice with a standard deviation) instead of one extra counting sweep.
    const setupPrefix = `let propagateNoData = params[paramsOffset] != 0.0;
  let minimumCountValue = params[paramsOffset + 1u];
  let minimumCount = max(u32(clamp(select(1.0, minimumCountValue, isFiniteValue(minimumCountValue)), 0.0, 4294967040.0)), 1u);
  var count = 0u;
  let isKept = ${props.mask ? 'mask[maskOffset + index] != 0u' : 'true'};`;
    const setupSuffix = `let isDefined = isKept && count >= minimumCount && (!propagateNoData || count == LAYER_COUNT);
  let nan = getNaN();`;
    const forEachValid = (
      statement: string
    ) => `for (var layer = 0u; layer < LAYER_COUNT; layer++) {
    var value = 0.0;
    if (!readLayer(layer, index, &value)) {
      continue;
    }
    ${statement}
  }`;
    const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
    if (output.sum || output.mean || output.standardDeviation || output.validCount) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-moments`,
          operation: OPERATION,
          variant: 'moments',
          bindings: [
            ...inputs,
            ...write('sumOut', output.sum),
            ...write('meanOut', output.mean),
            ...write('deviationOut', output.standardDeviation),
            ...write('countOut', output.validCount, 'u32')
          ],
          invocationCount: cellCount,
          declarations,
          body: `${setupPrefix}
  var sum = 0.0;
  ${forEachValid('sum = sum + value;\n    count += 1u;')}
  ${setupSuffix}
  let mean = sum / f32(max(count, 1u));
  ${output.sum ? 'sumOut[sumOutOffset + index] = select(nan, sum, isDefined);' : ''}
  ${output.mean ? 'meanOut[meanOutOffset + index] = select(nan, mean, isDefined);' : ''}
  ${output.validCount ? 'countOut[countOutOffset + index] = select(0u, count, isKept);' : ''}
  ${
    output.standardDeviation
      ? `var squaredDeviationSum = 0.0;
  ${forEachValid('let deviation = value - mean;\n    squaredDeviationSum = squaredDeviationSum + deviation * deviation;')}
  deviationOut[deviationOutOffset + index] = select(nan, sqrt(squaredDeviationSum / f32(max(count, 1u))), isDefined);`
      : ''
  }`
        })
      );
    }
    if (output.minimum || output.maximum || output.range) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-extremes`,
          operation: OPERATION,
          variant: 'extremes',
          bindings: [
            ...inputs,
            ...write('minimumOut', output.minimum),
            ...write('maximumOut', output.maximum),
            ...write('rangeOut', output.range)
          ],
          invocationCount: cellCount,
          declarations,
          body: `${setupPrefix}
  var minimum = 0.0;
  var maximum = 0.0;
  ${forEachValid(`if (count == 0u) {
      minimum = value;
      maximum = value;
    } else {
      minimum = min(minimum, value);
      maximum = max(maximum, value);
    }
    count += 1u;`)}
  ${setupSuffix}
  ${output.minimum ? 'minimumOut[minimumOutOffset + index] = select(nan, minimum, isDefined);' : ''}
  ${output.maximum ? 'maximumOut[maximumOutOffset + index] = select(nan, maximum, isDefined);' : ''}
  ${output.range ? 'rangeOut[rangeOutOffset + index] = select(nan, maximum - minimum, isDefined);' : ''}`
        })
      );
    }
    if (output.majority || output.minority || output.variety) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-frequencies`,
          operation: OPERATION,
          variant: 'frequencies',
          bindings: [
            ...inputs,
            ...write('majorityOut', output.majority),
            ...write('minorityOut', output.minority),
            ...write('varietyOut', output.variety, 'u32')
          ],
          invocationCount: cellCount,
          workgroupSize: 64,
          declarations,
          // Valid values are gathered once into a private array in layer order, so the pairwise
          // frequency comparison reads registers/private memory instead of re-reading the stack
          // LAYER_COUNT times per layer. Order is preserved, so first-occurrence rules are unchanged.
          body: `${setupPrefix}
  var gathered: array<f32, ${layerCount}>;
  ${forEachValid('gathered[count] = value;\n    count += 1u;')}
  ${setupSuffix}
  var majority = 0.0;
  var majorityCount = 0u;
  var minority = 0.0;
  var minorityCount = 0xffffffffu;
  var variety = 0u;
  for (var position = 0u; position < count; position++) {
    let value = gathered[position];
    var frequency = 0u;
    var isFirst = true;
    for (var other = 0u; other < count; other++) {
      if (gathered[other] == value) {
        frequency += 1u;
        if (other < position) {
          isFirst = false;
        }
      }
    }
    if (!isFirst) {
      continue;
    }
    variety += 1u;
    if (frequency > majorityCount || (frequency == majorityCount && value < majority)) {
      majority = value;
      majorityCount = frequency;
    }
    if (frequency < minorityCount || (frequency == minorityCount && value < minority)) {
      minority = value;
      minorityCount = frequency;
    }
  }
  ${output.majority ? 'majorityOut[majorityOutOffset + index] = select(nan, majority, isDefined);' : ''}
  ${output.minority ? 'minorityOut[minorityOutOffset + index] = select(nan, minority, isDefined);' : ''}
  ${output.variety ? 'varietyOut[varietyOutOffset + index] = select(0u, variety, isDefined);' : ''}`
        })
      );
    }
    return nodes;
  }
}

function getOutputEntries(
  output: GPURasterCellStatisticsOutput
): (readonly [keyof GPURasterCellStatisticsOutput, GraphDataView])[] {
  return (
    [
      'minimum',
      'maximum',
      'range',
      'sum',
      'mean',
      'standardDeviation',
      'majority',
      'minority',
      'variety',
      'validCount'
    ] as const
  ).flatMap(name => {
    const view = output[name];
    return view ? [[name, view as GraphDataView] as const] : [];
  });
}
