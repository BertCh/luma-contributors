// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGather, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {
  createSegmentSumNode,
  getSegmentSumDispatchShape,
  getSortKeyBits,
  type SortedSegmentReduction
} from '../../analysis-core/kernels/sorted-segment-sums';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ZONAL_QUOTIENT_HELPERS, ZONAL_WEIGHT_DENOMINATOR_WGSL} from './zonal-statistics-passes';

const OPERATION = 'GPUZonalStatistics';

/** Shares the variance sort between the fixed sums and the weight-pair reduction. @internal */
export function getZonalWeightedVarianceReductionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    pointFeatureRows: GraphDataView<'uint32'>;
    reductions: readonly SortedSegmentReduction[];
    weights: GraphDataView<'float32'>;
    valueMask: GraphDataView<'uint32'>;
    weightSums: GraphDataView<'float32'>;
    weightSquareSums: GraphDataView<'float32'>;
    minimumWeights: GraphDataView<'float32'>;
    weightDenominators: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, featureCount, pointFeatureRows} = props;
  const pointCount = pointFeatureRows.length;
  const sortKeys = createTransientView(graph, `${id}-sort-keys`, 'uint32', pointCount);
  const sortIndices = createTransientView(graph, `${id}-sort-indices`, 'uint32', pointCount);
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', pointCount);
  const sortedIndices = createTransientView(graph, `${id}-sorted-indices`, 'uint32', pointCount);
  const segmentOffsets = createTransientView(
    graph,
    `${id}-segment-offsets`,
    'uint32',
    featureCount + 1
  );
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-sort-prepare`,
      operation: OPERATION,
      variant: 'sort-prepare',
      bindings: [
        {name: 'pointFeatureRows', view: pointFeatureRows, type: 'u32', access: 'read'},
        {name: 'sortKeys', view: sortKeys, type: 'u32', access: 'read_write'},
        {name: 'sortIndices', view: sortIndices, type: 'u32', access: 'read_write'}
      ],
      invocationCount: pointCount,
      body: `sortKeys[sortKeysOffset + index] = min(pointFeatureRows[pointFeatureRowsOffset + index], ${featureCount}u);
  sortIndices[sortIndicesOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort`,
      keys: sortKeys,
      values: sortIndices,
      outputKeys: sortedKeys,
      outputValues: sortedIndices,
      keyBits: getSortKeyBits(featureCount)
    }).getCommandNodes(graph),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-segment-offsets`,
      operation: OPERATION,
      segmentCount: featureCount,
      sortedKeys,
      segmentOffsets
    })
  ];
  for (const {name, contributions, output} of props.reductions) {
    const sortedContributions = createTransientView(
      graph,
      `${id}-reduction-${name}-sorted`,
      'float32',
      pointCount
    );
    nodes.push(
      ...new GPUGather({
        id: `${id}-gather-${name}`,
        source: contributions,
        indices: sortedIndices,
        output: sortedContributions
      }).getCommandNodes(graph),
      createSegmentSumNode(graph, {
        id: `${id}-reduce-${name}`,
        operation: OPERATION,
        segmentCount: featureCount,
        input: sortedContributions,
        segmentOffsets,
        output
      })
    );
  }
  nodes.push(createWeightDenominatorNode(graph, {...props, sortedIndices, segmentOffsets}));
  return nodes;
}

// Store W in exponent/fraction form and P/W in weight units, where P is the sum of pair
// products. On merging, P = P_first + P_second + W_first * W_second. Evaluate the cross
// term as the smaller W times the larger W's share, so even an underflowed small share
// cannot lose the dominant cross term.
const WEIGHT_PAIRS_WGSL = /* wgsl */ `
struct WeightPairs {
  fraction: f32,
  exponent: i32,
  pairsPerWeight: f32,
}

fn mergeWeightPairs(first: WeightPairs, second: WeightPairs) -> WeightPairs {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let scale = max(first.exponent, second.exponent);
  let scaledFirst = ldexp(first.fraction, first.exponent - scale);
  let scaledSecond = ldexp(second.fraction, second.exponent - scale);
  let total = scaledFirst + scaledSecond;
  let firstShare = scaledFirst / total;
  let secondShare = scaledSecond / total;
  var crossTerm = 0.0;
  if (scaledFirst < scaledSecond) {
    crossTerm = ldexp(first.fraction * secondShare, first.exponent);
  } else {
    crossTerm = ldexp(second.fraction * firstShare, second.exponent);
  }
  let sum = frexp(total);
  let within = first.pairsPerWeight * firstShare + second.pairsPerWeight * secondShare;
  return WeightPairs(sum.fract, scale + sum.exp, within + crossTerm);
}`;

function createWeightDenominatorNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    featureCount: number;
    sortedIndices: GraphDataView<'uint32'>;
    segmentOffsets: GraphDataView<'uint32'>;
    weights: GraphDataView<'float32'>;
    valueMask: GraphDataView<'uint32'>;
    weightSums: GraphDataView<'float32'>;
    weightSquareSums: GraphDataView<'float32'>;
    minimumWeights: GraphDataView<'float32'>;
    weightDenominators: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const [invocationCount, workgroupSize] = getSegmentSumDispatchShape(props.featureCount);
  const segmentStride = invocationCount / workgroupSize;
  return createWGSLKernelNode(graph, {
    id: `${props.id}-weight-denominators`,
    operation: OPERATION,
    variant: 'weight-denominators',
    invocationCount,
    workgroupSize,
    guardIndex: false,
    bindings: [
      {name: 'sortedIndices', view: props.sortedIndices, type: 'u32', access: 'read'},
      {name: 'segmentOffsets', view: props.segmentOffsets, type: 'u32', access: 'read'},
      {name: 'weights', view: props.weights, type: 'f32', access: 'read'},
      {name: 'valueMask', view: props.valueMask, type: 'u32', access: 'read'},
      {name: 'weightSums', view: props.weightSums, type: 'f32', access: 'read'},
      {name: 'weightSquareSums', view: props.weightSquareSums, type: 'f32', access: 'read'},
      {name: 'minimumWeights', view: props.minimumWeights, type: 'f32', access: 'read'},
      {
        name: 'weightDenominators',
        view: props.weightDenominators,
        type: 'f32',
        access: 'read_write'
      }
    ],
    declarations: `${ZONAL_QUOTIENT_HELPERS}
${ZONAL_WEIGHT_DENOMINATOR_WGSL}
${WEIGHT_PAIRS_WGSL}
var<workgroup> usePairs: u32;
var<workgroup> partialPairs: array<WeightPairs, ${workgroupSize}>;`,
    body: /* wgsl */ `
  if (workgroupIndex >= ${segmentStride}u) { return; }
  for (var feature = workgroupIndex; feature < ${props.featureCount}u; feature += ${Math.max(segmentStride, 1)}u) {
    if (localInvocationIndex == 0u) {
      let weightSum = weightSums[weightSumsOffset + feature];
      let squares = weightSquareSums[weightSquareSumsOffset + feature];
      let nonnegative = minimumWeights[minimumWeightsOffset + feature] >= 0.0;
      let canUsePairs = nonnegative && weightSum > 0.0 && isFiniteValue(weightSum);
      var denominator = 0.0;
      usePairs = 0u;
      if (canUsePairs && (!isFiniteValue(squares) || bitcast<u32>(squares) < 0x00800000u)) {
        usePairs = 1u;
      } else {
        denominator = getZonalWeightDenominator(weightSum, squares);
        // Switch when subtraction may lose twelve or more bits of precision.
        usePairs = select(0u, 1u, canUsePairs && denominator <= weightSum * 0.000244140625);
      }
      weightDenominators[weightDenominatorsOffset + feature] = denominator;
    }
    if (workgroupUniformLoad(&usePairs) != 0u) {
      var pairs = WeightPairs(0.0, 0i, 0.0);
      let begin = segmentOffsets[segmentOffsetsOffset + feature];
      let end = segmentOffsets[segmentOffsetsOffset + feature + 1u];
      for (var row = begin + localInvocationIndex; row < end; row += ${workgroupSize}u) {
        let point = sortedIndices[sortedIndicesOffset + row];
        if (valueMask[valueMaskOffset + point] != 0u) {
          let weight = frexp(weights[weightsOffset + point]);
          pairs = mergeWeightPairs(pairs, WeightPairs(weight.fract, weight.exp, 0.0));
        }
      }
      partialPairs[localInvocationIndex] = pairs;
      workgroupBarrier();
      for (var stride = ${workgroupSize / 2}u; stride > 0u; stride /= 2u) {
        if (localInvocationIndex < stride) {
          partialPairs[localInvocationIndex] = mergeWeightPairs(
            partialPairs[localInvocationIndex], partialPairs[localInvocationIndex + stride]
          );
        }
        workgroupBarrier();
      }
      if (localInvocationIndex == 0u) {
        weightDenominators[weightDenominatorsOffset + feature] = 2.0 * partialPairs[0].pairsPerWeight;
      }
    }
    workgroupBarrier();
  }`
  });
}
