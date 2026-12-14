// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createAnalysisScratchVector} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createTransientView,
  GPUGraphVectorView as GraphVectorView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  planGraphChunkDispatch,
  createGraphChunkDispatchParameters,
  validateGraphChunkDispatchBindings
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createCellRowKernelNode} from '../cell-aggregation/cell-row-kernel';
import {
  getGraphViewChunks,
  isGraphVectorView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';

const OPERATION = 'GPUZonalStatistics';

/** Bit pattern of the quiet NaN written for undefined statistics. @internal */
export const ZONAL_STATISTICS_NAN_BITS = '0x7fc00000u';

/** Statistic whose `[min, max]` extent can be published. */
export type ZonalStatisticsExtentStatistic =
  | 'count'
  | 'sum'
  | 'mean'
  | 'minimum'
  | 'maximum'
  | 'density';

/** Which statistics must be computed for one set of requested outputs. @internal */
export type ZonalStatisticsPlan = {
  /** Per-feature assigned point counts are needed. */
  needPointCount: boolean;
  /** Per-feature counts of value-valid rows are needed. */
  needValidCount: boolean;
  /** Per-feature sums are needed. */
  needSum: boolean;
  /** Per-feature weight sums are needed. */
  needWeightSum: boolean;
  /** Per-feature means are needed. */
  needMean: boolean;
  /** Per-feature minima are needed. */
  needMinimum: boolean;
  /** Per-feature maxima are needed. */
  needMaximum: boolean;
  /** Per-feature densities are needed. */
  needDensities: boolean;
  /** Per-feature weight-sum densities are needed. */
  needWeightedDensities: boolean;
  /** Per-feature variances or standard deviations are needed. */
  needVariance: boolean;
  /** Per-feature sums of squared weights are needed (weighted variances). */
  needWeightSquareSum: boolean;
  /** The GPU must compute polygon areas (otherwise caller `areas` are used or areas are not needed). */
  needGPUAreas: boolean;
  /** Any statistic that depends on a per-point value is needed. */
  needValueStatistics: boolean;
};

/** Output presence flags consumed by {@link getZonalStatisticsPlan}. @internal */
export type ZonalStatisticsPlanInput = {
  /** Requested outputs, reduced to presence flags. */
  outputs: {
    pointCount: boolean;
    validCount: boolean;
    sum: boolean;
    weightSum: boolean;
    mean: boolean;
    minimum: boolean;
    maximum: boolean;
    densities: boolean;
    featureAreas: boolean;
    extent: boolean;
    weightedDensities?: boolean;
    variance?: boolean;
    standardDeviation?: boolean;
  };
  /** Statistic that `extent` summarizes. */
  extentStatistic?: ZonalStatisticsExtentStatistic;
  /** Whether per-point weights were given. */
  hasWeights: boolean;
  /** Whether caller-provided per-feature areas were given. */
  hasAreas: boolean;
  /** Whether sums use the sorted segmented reduction (it needs no per-feature counts). */
  sorted: boolean;
};

/** Resolves which statistics are computed, including transients for derived statistics. @internal */
export function getZonalStatisticsPlan(input: ZonalStatisticsPlanInput): ZonalStatisticsPlan {
  const {outputs, extentStatistic, hasWeights, hasAreas} = input;
  const extent = outputs.extent ? extentStatistic : undefined;
  const needVariance = Boolean(outputs.variance || outputs.standardDeviation);
  const needWeightedDensities = Boolean(outputs.weightedDensities);
  const needMean = outputs.mean || extent === 'mean' || needVariance;
  const needDensities = outputs.densities || extent === 'density';
  const needMinimum = outputs.minimum || extent === 'minimum';
  const needMaximum = outputs.maximum || extent === 'maximum';
  const needSum = outputs.sum || needMean || extent === 'sum';
  const needValidCount = outputs.validCount || ((needMean || needVariance) && !hasWeights);
  const needWeightSum =
    outputs.weightSum || ((needMean || needVariance) && hasWeights) || needWeightedDensities;
  const needPointCount =
    outputs.pointCount || needDensities || outputs.extent || extent === 'count';
  return {
    needPointCount,
    // Variances need the valid-row count to require at least two rows, weighted or not.
    needValidCount: needValidCount || needVariance,
    needSum,
    needWeightSum,
    needMean,
    needMinimum,
    needMaximum,
    needDensities,
    needWeightedDensities,
    needVariance,
    needWeightSquareSum: needVariance && hasWeights,
    needGPUAreas: outputs.featureAreas || ((needDensities || needWeightedDensities) && !hasAreas),
    needValueStatistics:
      needValidCount || needVariance || needSum || needWeightSum || needMinimum || needMaximum
  };
}

/** Creates float32 scratch rows with the chunk topology of `template`. @internal */
export function createTransientFloat32Rows<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  template: GraphDataView<'float32'> | GraphVectorView<'float32'>
): GraphDataView<'float32'> | GraphVectorView<'float32'> {
  return isGraphVectorView(template)
    ? createAnalysisScratchVector(graph, id, template)
    : createTransientView(graph, id, 'float32', template.length);
}

const FINITE_HELPERS = /* wgsl */ `
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
${IS_FINITE_VALUE_WGSL}`;

/** Float32 classification and quotient helpers for zonal statistic kernels. @internal */
export const ZONAL_QUOTIENT_HELPERS = /* wgsl */ `${FINITE_HELPERS}
${SCALED_QUOTIENT_WGSL}
fn getZonalQuotient(numerator: f32, denominator: f32) -> f32 {
  if (isFiniteValue(numerator) && isFiniteValue(denominator) && denominator != 0.0) {
    return getScaledQuotient(numerator, denominator, 1.0, 0);
  }
  return numerator / denominator;
}`;

/** The ordinary reliability-weight denominator, including the signed-weight path. @internal */
export const ZONAL_WEIGHT_DENOMINATOR_WGSL = /* wgsl */ `
fn getZonalWeightDenominator(weightSum: f32, squares: f32) -> f32 {
  if (weightSum == 0.0) { return 0.0; }
  return weightSum - getZonalQuotient(squares, weightSum);
}`;

/** Rows produced by the per-point prepare kernels. @internal */
export type ZonalStatisticsPreparedRows = {
  /** 1 when the row has a finite value (and finite weight when weights are given). */
  valueMask: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
  /** `w * v` or `v` for valid rows and 0 otherwise, chunked like the values. */
  sumContributions?: GraphDataView<'float32'> | GraphVectorView<'float32'>;
  /** `w` for valid rows and 0 otherwise, chunked like the values. */
  weightContributions?: GraphDataView<'float32'> | GraphVectorView<'float32'>;
};

/** Writes validity and contribution rows, one kernel per non-empty value chunk. @internal */
export function createZonalStatisticsPrepareNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    values: GraphDataView<'float32'> | GraphVectorView<'float32'>;
    weights?: GraphDataView<'float32'> | GraphVectorView<'float32'>;
    valueMask: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
    sumContributions?: GraphDataView<'float32'> | GraphVectorView<'float32'>;
    weightContributions?: GraphDataView<'float32'> | GraphVectorView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const valueChunks = getGraphViewChunks(props.values);
  const weightChunks = props.weights ? getGraphViewChunks(props.weights) : [];
  const maskChunks = getGraphViewChunks(props.valueMask);
  const sumChunks = props.sumContributions ? getGraphViewChunks(props.sumContributions) : [];
  const weightContributionChunks = props.weightContributions
    ? getGraphViewChunks(props.weightContributions)
    : [];
  const isVector = isGraphVectorView(props.values);
  const chunkPlan = isVector
    ? planGraphChunkDispatch(props.id, {
        values: props.values,
        weights: props.weights,
        valueMask: props.valueMask,
        sumContributions: props.sumContributions,
        weightContributions: props.weightContributions
      })
    : undefined;
  if (chunkPlan) validateGraphChunkDispatchBindings(graph, props.id, chunkPlan);
  const parameters = chunkPlan
    ? createGraphChunkDispatchParameters(graph, {id: `${props.id}-prepare-chunks`, plan: chunkPlan})
    : undefined;
  nodes.push(...(parameters?.nodes ?? []));
  for (const [chunkIndex, valueChunk] of valueChunks.entries()) {
    if (valueChunk.length === 0) {
      continue;
    }
    const weightChunk = weightChunks[chunkIndex];
    const sumChunk = sumChunks[chunkIndex];
    const weightContributionChunk = weightContributionChunks[chunkIndex];
    const bindings: WGSLKernelBinding[] = [
      {name: 'values', view: valueChunk, type: 'f32', access: 'read'}
    ];
    if (weightChunk) {
      bindings.push({name: 'weights', view: weightChunk, type: 'f32', access: 'read'});
    }
    bindings.push({
      name: 'valueMask',
      view: maskChunks[chunkIndex],
      type: 'u32',
      access: 'read_write'
    });
    if (sumChunk) {
      bindings.push({name: 'sumContributions', view: sumChunk, type: 'f32', access: 'read_write'});
    }
    if (weightContributionChunk) {
      bindings.push({
        name: 'weightContributions',
        view: weightContributionChunk,
        type: 'f32',
        access: 'read_write'
      });
    }
    const createNode = (nodeProps: WGSLKernelProps<Parameters>) =>
      parameters
        ? createCellRowKernelNode(graph, {
            id: nodeProps.id,
            operation: OPERATION,
            variant: 'prepare',
            length: valueChunk.length,
            parameters: parameters.slots[chunkIndex],
            bindings: bindings.map(binding => ({...binding, components: 1})),
            declarations: nodeProps.declarations,
            body: nodeProps.body
          })
        : createWGSLKernelNode<Parameters>(graph, nodeProps);
    nodes.push(
      createNode({
        id: isVector ? `${props.id}-prepare-chunk-${chunkIndex}` : `${props.id}-prepare`,
        operation: OPERATION,
        variant: 'prepare',
        bindings,
        invocationCount: valueChunk.length,
        declarations: FINITE_HELPERS,
        body: `let value = values[valuesOffset + index];
  ${weightChunk ? 'let weight = weights[weightsOffset + index];' : ''}
  let valid = isFiniteValue(value)${weightChunk ? ' && isFiniteValue(weight)' : ''};
  valueMask[valueMaskOffset + index] = select(0u, 1u, valid);
  ${
    sumChunk
      ? `let product = ${weightChunk ? 'weight * value' : 'value'};
  sumContributions[sumContributionsOffset + index] = select(0.0, product, valid && isFiniteValue(product));`
      : ''
  }
  ${
    weightContributionChunk
      ? 'weightContributions[weightContributionsOffset + index] = select(0.0, weight, valid);'
      : ''
  }`
      })
    );
  }
  return nodes;
}

/**
 * Computes one polygon-feature area per invocation, `|shell| - sum |holes|` summed over polygons.
 *
 * Each ring's shoelace sum is taken relative to its first finite vertex to reduce float32
 * cancellation. Non-finite vertices are skipped, joining their neighbors. Rings that do not fit
 * the offset arrays contribute 0, and so do features whose polygon range is invalid.
 *
 * @internal
 */
export function createZonalStatisticsAreaNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    positions: GraphDataView<'float32x2'>;
    featureOffsets: GraphDataView<'uint32'>;
    polygonOffsets: GraphDataView<'uint32'>;
    ringOffsets: GraphDataView<'uint32'>;
    areas: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'area',
    bindings: [
      {name: 'polygonPositions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'featureOffsets', view: props.featureOffsets, type: 'u32', access: 'read'},
      {name: 'polygonOffsets', view: props.polygonOffsets, type: 'u32', access: 'read'},
      {name: 'ringOffsets', view: props.ringOffsets, type: 'u32', access: 'read'},
      {name: 'areas', view: props.areas, type: 'f32', access: 'read_write'}
    ],
    invocationCount: props.featureCount,
    declarations: `${FINITE_HELPERS}
const POLYGON_COUNT: u32 = ${props.polygonOffsets.length - 1}u;
const RING_COUNT: u32 = ${props.ringOffsets.length - 1}u;
const VERTEX_COUNT: u32 = ${props.positions.length}u;

fn getRingArea(vertexStart: u32, vertexEnd: u32) -> f32 {
  var origin = vec2f(0.0);
  var hasOrigin = false;
  var previous = vec2f(0.0);
  var twiceArea = 0.0;
  for (var vertex = vertexStart; vertex < vertexEnd; vertex++) {
    let position = vec2f(
      polygonPositions[polygonPositionsOffset + vertex * 2u],
      polygonPositions[polygonPositionsOffset + vertex * 2u + 1u]
    );
    if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) {
      continue;
    }
    if (!hasOrigin) {
      origin = position;
      hasOrigin = true;
      previous = vec2f(0.0);
      continue;
    }
    let current = position - origin;
    // The closing edge ends at the origin, so its cross product is zero.
    twiceArea += previous.x * current.y - previous.y * current.x;
    previous = current;
  }
  return abs(twiceArea) * 0.5;
}`,
    body: `var area = 0.0;
  let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  if (polygonStart <= polygonEnd && polygonEnd <= POLYGON_COUNT) {
    for (var polygon = polygonStart; polygon < polygonEnd; polygon++) {
      let ringStart = polygonOffsets[polygonOffsetsOffset + polygon];
      let ringEnd = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
      if (ringStart > ringEnd || ringEnd > RING_COUNT) {
        continue;
      }
      for (var ring = ringStart; ring < ringEnd; ring++) {
        let vertexStart = ringOffsets[ringOffsetsOffset + ring];
        let vertexEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
        if (vertexStart > vertexEnd || vertexEnd > VERTEX_COUNT) {
          continue;
        }
        let ringArea = getRingArea(vertexStart, vertexEnd);
        area += select(-ringArea, ringArea, ring == ringStart);
      }
    }
  }
  areas[areasOffset + index] = area;`
  });
}

/** Writes means: `sum / valueCount`, or `sum / weightSum` with weights; NaN when undefined. @internal */
export function createZonalStatisticsMeanNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    sums: GraphDataView<'float32'>;
    valueCounts?: GraphDataView<'uint32'>;
    weightSums?: GraphDataView<'float32'>;
    means: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const weighted = Boolean(props.weightSums);
  const bindings: WGSLKernelBinding[] = [
    {name: 'sums', view: props.sums, type: 'f32', access: 'read'}
  ];
  if (props.weightSums) {
    bindings.push({name: 'weightSums', view: props.weightSums, type: 'f32', access: 'read'});
  } else {
    bindings.push({name: 'valueCounts', view: props.valueCounts!, type: 'u32', access: 'read'});
  }
  bindings.push({name: 'means', view: props.means, type: 'u32', access: 'read_write'});
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'means',
    bindings,
    invocationCount: props.featureCount,
    declarations: ZONAL_QUOTIENT_HELPERS,
    body: weighted
      ? `let weightSum = weightSums[weightSumsOffset + index];
  var mean = ${ZONAL_STATISTICS_NAN_BITS};
  if (weightSum != 0.0) {
    mean = bitcast<u32>(getZonalQuotient(sums[sumsOffset + index], weightSum));
  }
  means[meansOffset + index] = mean;`
      : `let valueCount = valueCounts[valueCountsOffset + index];
  var mean = ${ZONAL_STATISTICS_NAN_BITS};
  if (valueCount != 0u) {
    mean = bitcast<u32>(getZonalQuotient(sums[sumsOffset + index], f32(valueCount)));
  }
  means[meansOffset + index] = mean;`
  });
}

/** Writes `count / area` where the area is finite and positive, NaN otherwise. @internal */
export function createZonalStatisticsDensityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    counts: GraphDataView<'uint32'>;
    areas: GraphDataView<'float32'>;
    densities: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'densities',
    bindings: [
      {name: 'counts', view: props.counts, type: 'u32', access: 'read'},
      {name: 'areas', view: props.areas, type: 'f32', access: 'read'},
      {name: 'densities', view: props.densities, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.featureCount,
    declarations: ZONAL_QUOTIENT_HELPERS,
    body: `let area = areas[areasOffset + index];
  var density = ${ZONAL_STATISTICS_NAN_BITS};
  if (isFiniteValue(area) && area > 0.0) {
    density = bitcast<u32>(getZonalQuotient(f32(counts[countsOffset + index]), area));
  }
  densities[densitiesOffset + index] = density;`
  });
}

/**
 * Publishes the `[min, max]` extent of one per-feature statistic over qualifying features.
 *
 * A kernel writes the statistic as float32 plus a 0/1 qualification mask (count > 0 and finite
 * statistic); `GPUReduction` `'extent'` reduces the masked values and writes `[0, 0]` when no
 * feature qualifies.
 *
 * @internal
 */
export function getZonalStatisticsExtentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    statistic: ZonalStatisticsExtentStatistic;
    counts: GraphDataView<'uint32'>;
    /** The float32 per-feature statistic view; unused for `'count'`. */
    statisticView?: GraphDataView<'float32'>;
    extent: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const values = createTransientView(
    graph,
    `${props.id}-extent-values`,
    'float32',
    props.featureCount
  );
  const mask = createTransientView(graph, `${props.id}-extent-mask`, 'uint32', props.featureCount);
  const bindings: WGSLKernelBinding[] = [
    {name: 'counts', view: props.counts, type: 'u32', access: 'read'}
  ];
  if (props.statisticView) {
    bindings.push({name: 'statistic', view: props.statisticView, type: 'f32', access: 'read'});
  }
  bindings.push(
    {name: 'extentValues', view: values, type: 'f32', access: 'read_write'},
    {name: 'extentMask', view: mask, type: 'u32', access: 'read_write'}
  );
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-extent-prepare`,
      operation: OPERATION,
      variant: 'extent-prepare',
      bindings,
      invocationCount: props.featureCount,
      declarations: FINITE_HELPERS,
      body: `let count = counts[countsOffset + index];
  let value = ${props.statisticView ? 'statistic[statisticOffset + index]' : 'f32(count)'};
  let qualifies = count > 0u && isFiniteValue(value);
  extentValues[extentValuesOffset + index] = select(0.0, value, qualifies);
  extentMask[extentMaskOffset + index] = select(0u, 1u, qualifies);`
    })
  ];
  nodes.push(
    ...new GPUReduction({
      id: `${props.id}-extent`,
      input: values,
      mask,
      output: props.extent,
      operation: 'extent'
    }).getCommandNodes(graph)
  );
  return nodes;
}

/** Writes `weightSum / area` where the area is finite and positive, NaN otherwise. @internal */
export function createZonalStatisticsWeightedDensityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    weightSums: GraphDataView<'float32'>;
    areas: GraphDataView<'float32'>;
    weightedDensities: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'weighted-densities',
    bindings: [
      {name: 'weightSums', view: props.weightSums, type: 'f32', access: 'read'},
      {name: 'areas', view: props.areas, type: 'f32', access: 'read'},
      {name: 'densities', view: props.weightedDensities, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.featureCount,
    declarations: ZONAL_QUOTIENT_HELPERS,
    body: `let area = areas[areasOffset + index];
  var density = ${ZONAL_STATISTICS_NAN_BITS};
  if (isFiniteValue(area) && area > 0.0) {
    density = bitcast<u32>(getZonalQuotient(weightSums[weightSumsOffset + index], area));
  }
  densities[densitiesOffset + index] = density;`
  });
}

/**
 * Writes the per-point deviation terms of a variance pass around per-feature `means`, for valid
 * rows assigned to a feature, else 0: `w * (v - mean)` (`linearDeviations`), `w * (v - mean)^2`
 * (`squaredDeviations`) and, with weights, `w^2` (`weightSquares`). Each output is optional;
 * only the bindings of the requested outputs are declared. Packed views only. @internal
 */
export function createZonalStatisticsDeviationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    values: GraphDataView<'float32'>;
    weights?: GraphDataView<'float32'>;
    valueMask: GraphDataView<'uint32'>;
    pointFeatureRows: GraphDataView<'uint32'>;
    means: GraphDataView<'float32'>;
    squaredDeviations?: GraphDataView<'float32'>;
    linearDeviations?: GraphDataView<'float32'>;
    weightSquares?: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'values', view: props.values, type: 'f32', access: 'read'}
  ];
  if (props.weights) {
    bindings.push({name: 'weights', view: props.weights, type: 'f32', access: 'read'});
  }
  bindings.push(
    {name: 'valueMask', view: props.valueMask, type: 'u32', access: 'read'},
    {name: 'pointFeatureRows', view: props.pointFeatureRows, type: 'u32', access: 'read'},
    {name: 'means', view: props.means, type: 'f32', access: 'read'}
  );
  if (props.squaredDeviations) {
    bindings.push({
      name: 'squaredDeviations',
      view: props.squaredDeviations,
      type: 'f32',
      access: 'read_write'
    });
  }
  if (props.linearDeviations) {
    bindings.push({
      name: 'linearDeviations',
      view: props.linearDeviations,
      type: 'f32',
      access: 'read_write'
    });
  }
  if (props.weightSquares) {
    bindings.push({
      name: 'weightSquares',
      view: props.weightSquares,
      type: 'f32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: [
      'deviations',
      props.squaredDeviations ? 'squared' : '',
      props.linearDeviations ? 'linear' : '',
      props.weightSquares ? 'weight-squares' : ''
    ]
      .filter(Boolean)
      .join('-'),
    bindings,
    invocationCount: props.values.length,
    declarations: `${FINITE_HELPERS}
const FEATURE_COUNT: u32 = ${props.featureCount}u;`,
    body: `let row = pointFeatureRows[pointFeatureRowsOffset + index];
  let valid = row < FEATURE_COUNT && valueMask[valueMaskOffset + index] != 0u;
  ${props.weights ? 'let weight = weights[weightsOffset + index];' : 'let weight = 1.0;'}
  let deviation = values[valuesOffset + index] - means[meansOffset + select(0u, row, valid)];
  // Terms that overflow float32 are dropped, as products are in the sums.
  ${
    props.squaredDeviations
      ? `let squaredTerm = weight * deviation * deviation;
  squaredDeviations[squaredDeviationsOffset + index] = select(0.0, squaredTerm, valid && isFiniteValue(squaredTerm));`
      : ''
  }
  ${
    props.linearDeviations
      ? `let linearTerm = weight * deviation;
  linearDeviations[linearDeviationsOffset + index] = select(0.0, linearTerm, valid && isFiniteValue(linearTerm));`
      : ''
  }
  ${props.weightSquares ? 'weightSquares[weightSquaresOffset + index] = select(0.0, weight * weight, valid);' : ''}`
  });
}

/**
 * Refines float32 per-feature means with the sums of the deviations around them:
 * `mean + sum w (v - mean) / V1`, `V1 = sum w` or the valid-row count. A float32 sum of values
 * near 1e7 over many rows can leave the first mean several units off; the deviations are small,
 * so their sum is accurate and the refined mean is close to the float64 mean. Means that are not
 * finite, or whose correction is not finite, are kept. @internal
 */
export function createZonalStatisticsRefinedMeanNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    means: GraphDataView<'float32'>;
    linearDeviationSums: GraphDataView<'float32'>;
    valueCounts?: GraphDataView<'uint32'>;
    weightSums?: GraphDataView<'float32'>;
    refinedMeans: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const weighted = Boolean(props.weightSums);
  const bindings: WGSLKernelBinding[] = [
    {name: 'means', view: props.means, type: 'f32', access: 'read'},
    {name: 'linearDeviationSums', view: props.linearDeviationSums, type: 'f32', access: 'read'}
  ];
  if (props.weightSums) {
    bindings.push({name: 'weightSums', view: props.weightSums, type: 'f32', access: 'read'});
  } else {
    bindings.push({name: 'valueCounts', view: props.valueCounts!, type: 'u32', access: 'read'});
  }
  bindings.push({
    name: 'refinedMeans',
    view: props.refinedMeans,
    type: 'f32',
    access: 'read_write'
  });
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: weighted ? 'refined-means-weighted' : 'refined-means',
    bindings,
    invocationCount: props.featureCount,
    declarations: ZONAL_QUOTIENT_HELPERS,
    body: `let mean = means[meansOffset + index];
  let total = ${weighted ? 'weightSums[weightSumsOffset + index]' : 'f32(valueCounts[valueCountsOffset + index])'};
  var refined = mean;
  if (isFiniteValue(mean) && total != 0.0) {
    let candidate = mean + getZonalQuotient(linearDeviationSums[linearDeviationSumsOffset + index], total);
    refined = select(mean, candidate, isFiniteValue(candidate));
  }
  refinedMeans[refinedMeansOffset + index] = refined;`
  });
}

/**
 * Writes unbiased variances and standard deviations from the squared-deviation sums. Unweighted:
 * `ssd / (n - 1)`. With reliability weights: `ssd / (V1 - V2 / V1)` with `V1 = sum w` and
 * `V2 = sum w^2` (numpy `cov(aweights=w, ddof=1)`). With `linearDeviationSums` (`lds`, the sum of
 * `w * (v - m)` around the same means `m`), `ssd` is replaced by the corrected two-pass term
 * `ssd - (lds / V1) * lds`, clamped to zero only for unweighted or certified nonnegative weights.
 * Signed weights retain negative corrected sums. The correction removes the error of a mean that is not exactly the
 * float64 mean (with `V1` the valid-row count when unweighted). NaN with fewer than two valid rows
 * or a non-positive denominator. @internal
 */
export function createZonalStatisticsVarianceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    valueCounts: GraphDataView<'uint32'>;
    squaredDeviationSums: GraphDataView<'float32'>;
    linearDeviationSums?: GraphDataView<'float32'>;
    weightSums?: GraphDataView<'float32'>;
    weightSquareSums?: GraphDataView<'float32'>;
    weightDenominators?: GraphDataView<'float32'>;
    minimumWeights?: GraphDataView<'float32'>;
    variances?: GraphDataView<'float32'>;
    standardDeviations?: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const weightStatistic = props.weightDenominators ?? props.weightSquareSums;
  const weightStatisticName = props.weightDenominators ? 'weightDenominators' : 'weightSquareSums';
  const weighted = Boolean(props.weightSums && weightStatistic);
  const bindings: WGSLKernelBinding[] = [
    {name: 'valueCounts', view: props.valueCounts, type: 'u32', access: 'read'},
    {name: 'squaredDeviationSums', view: props.squaredDeviationSums, type: 'f32', access: 'read'}
  ];
  if (props.linearDeviationSums) {
    bindings.push({
      name: 'linearDeviationSums',
      view: props.linearDeviationSums,
      type: 'f32',
      access: 'read'
    });
  }
  if (weighted) {
    bindings.push(
      {name: 'weightSums', view: props.weightSums!, type: 'f32', access: 'read'},
      {name: weightStatisticName, view: weightStatistic!, type: 'f32', access: 'read'}
    );
  }
  if (weighted && props.minimumWeights) {
    bindings.push({
      name: 'minimumWeights',
      view: props.minimumWeights,
      type: 'f32',
      access: 'read'
    });
  }
  if (props.variances) {
    bindings.push({name: 'variances', view: props.variances, type: 'u32', access: 'read_write'});
  }
  if (props.standardDeviations) {
    bindings.push({
      name: 'standardDeviations',
      view: props.standardDeviations,
      type: 'u32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `${weighted ? 'variances-weighted' : 'variances'}${props.linearDeviationSums ? '-corrected' : ''}`,
    bindings,
    invocationCount: props.featureCount,
    declarations: `${ZONAL_QUOTIENT_HELPERS}
${weighted && !props.weightDenominators ? ZONAL_WEIGHT_DENOMINATOR_WGSL : ''}`,
    body: `let valueCount = valueCounts[valueCountsOffset + index];
  var variance = ${ZONAL_STATISTICS_NAN_BITS};
  var deviation = ${ZONAL_STATISTICS_NAN_BITS};
  let denominator = ${
    weighted
      ? props.weightDenominators
        ? 'weightDenominators[weightDenominatorsOffset + index]'
        : 'getZonalWeightDenominator(weightSums[weightSumsOffset + index], weightSquareSums[weightSquareSumsOffset + index])'
      : 'f32(valueCount) - 1.0'
  };
  var squaredDeviationSum = squaredDeviationSums[squaredDeviationSumsOffset + index];
  ${
    props.linearDeviationSums
      ? `let linearDeviationSum = linearDeviationSums[linearDeviationSumsOffset + index];
  let total = ${weighted ? 'weightSums[weightSumsOffset + index]' : 'f32(valueCount)'};
  if (total != 0.0) {
    let correction = getZonalQuotient(linearDeviationSum, total) * linearDeviationSum;
    if (isFiniteValue(correction)) {
      squaredDeviationSum = squaredDeviationSum - correction;
      ${
        weighted
          ? props.minimumWeights
            ? 'if (minimumWeights[minimumWeightsOffset + index] >= 0.0) { squaredDeviationSum = max(0.0, squaredDeviationSum); }'
            : '// Without a weight-sign certificate, preserve signed-weight results.'
          : 'squaredDeviationSum = max(0.0, squaredDeviationSum);'
      }
    }
  }`
      : ''
  }
  if (valueCount >= 2u && denominator > 0.0) {
    let result = getZonalQuotient(squaredDeviationSum, denominator);
    variance = bitcast<u32>(result);
    // sqrt of a negative runtime input is indeterminate in WGSL; retain the explicit NaN.
    if (result >= 0.0) { deviation = bitcast<u32>(sqrt(result)); }
  }
  ${props.variances ? 'variances[variancesOffset + index] = variance;' : ''}
  ${props.standardDeviations ? 'standardDeviations[standardDeviationsOffset + index] = deviation;' : ''}`
  });
}
