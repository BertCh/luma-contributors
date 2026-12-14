// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  isGraphDataView,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {DECODE_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DYADIC_ORDER_STATISTIC_RANK_WGSL,
  ORDER_STATISTIC_WGSL
} from '../../dataframe-analysis/column-classification/order-statistic-wgsl';

const OPERATION = 'GPURoofStatisticsRecipe';

/** Reuse the shared dyadic product to retain the fraction even when the rank exceeds 2^23. */
export const ROOF_HEIGHT_QUANTILE_WGSL = /* wgsl */ `
${UINT64_WGSL}
${DYADIC_ORDER_STATISTIC_RANK_WGSL}
fn getRoofHeightQuantileRank(count: u32, probability: f32) -> DyadicOrderStatisticProduct {
  return getDyadicOrderStatisticProduct(count - 1u, probability);
}`;

/**
 * Append a reader of the zonal median's sorted keys and offsets. Keep the binding lookup here
 * until the zonal distribution offers a typed segment handoff. Validate the producer's declared
 * read ranges at graph construction so a layout change cannot silently select different data.
 */
export function getRoofHeightQuantileNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    distributionId: string;
    nodes: readonly GPUCommandNode<Parameters>[];
    cellCount: number;
    median: GraphDataView<'float32'>;
    probabilities: GraphDataView<'float32'>;
    quantiles: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const {id, distributionId, nodes, cellCount, probabilities, median, quantiles} = props;
  const summary = nodes.find(
    node => node.type === 'compute' && node.id === `${distributionId}-summary`
  );
  function readSummaryView(name: string, length: number): GraphDataView<'uint32'> {
    const bufferId = `${distributionId}-${name}`;
    const use = summary?.resources?.find(
      resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read' &&
        isGraphDataView(resource.buffer) &&
        resource.buffer.buffer.id === bufferId
    );
    const view = use && 'buffer' in use ? use.buffer : undefined;
    validateRequirement(
      id,
      isGraphDataView(view),
      `height distribution summary must expose ${name} as a packed read view`
    );
    validateSinglePackedView(view, ['uint32'], `${id} height distribution ${name}`);
    validateViewLength(id, `height distribution ${name}`, view, length);
    return view;
  }
  const segmentOffsets = readSummaryView('segment-offsets', median.length + 1);
  const sortedValues = readSummaryView('sorted-values', cellCount);
  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: OPERATION,
    invocationCount: quantiles.length,
    bindings: [
      {name: 'probabilities', view: probabilities, type: 'f32', access: 'read'},
      {name: 'median', view: median, type: 'u32', access: 'read'},
      {name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read'},
      {name: 'sortedValues', view: sortedValues, type: 'u32', access: 'read'},
      {name: 'quantiles', view: quantiles, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
const PROBABILITY_COUNT: u32 = ${probabilities.length}u;
${DECODE_ORDERED_KEY_WGSL}
${ORDER_STATISTIC_WGSL}
${ROOF_HEIGHT_QUANTILE_WGSL}

fn getQuantileBits(index: u32) -> u32 {
  let footprint = index / PROBABILITY_COUNT;
  let probability = probabilities[probabilitiesOffset + index % PROBABILITY_COUNT];
  let first = segmentOffsets[segmentOffsetsOffset + footprint];
  let count = segmentOffsets[segmentOffsetsOffset + footprint + 1u] - first;
  if (count == 0u || !isOrderStatisticProbability(probability)) { return 0x7fc00000u; }
  if (probability == 0.5) { return median[medianOffset + footprint]; }
  let rank = getRoofHeightQuantileRank(count, probability);
  let lower = decodeOrderedKey(sortedValues[sortedValuesOffset + first + rank.whole]);
  if (all(rank.remainder == vec2<u32>(0u))) { return bitcast<u32>(lower); }
  let upper = decodeOrderedKey(sortedValues[sortedValuesOffset + first + rank.whole + 1u]);
  // The cell cap leaves bit 31 clear. A runtime zero preserves the float32 interpolation steps.
  let value = interpolateOrderStatistic(lower, upper, getDyadicOrderStatisticFraction(rank), count >> 31u);
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`,
    body: 'quantiles[quantilesOffset + index] = getQuantileBits(index);'
  });
}
