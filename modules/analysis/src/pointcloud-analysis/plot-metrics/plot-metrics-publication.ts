// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointCloudPlotMetricsProps} from './gpu-pointcloud-plot-metrics';
import {GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT} from './plot-metrics-parameters';

const OPERATION = 'GPUPointCloudPlotMetrics';

export type PlotMetricsSortedRows = {
  segmentOffsets: GraphDataView<'uint32'>;
  sortedHeights: GraphDataView<'uint32'>;
  returnCounts?: GraphDataView<'uint32'>;
};

const PERCENTILE_WGSL = /* wgsl */ `
${UINT64_WGSL}
${DECODE_ORDERED_KEY_WGSL}

fn readSortedHeight(row: u32) -> f32 {
  return decodeOrderedKey(sortedHeights[sortedHeightsOffset + row]);
}

fn interpolatePercentile(first: u32, count: u32, probabilityWord: u32) -> f32 {
  let exponent = (probabilityWord >> 23u) & 0xffu;
  let significand = (probabilityWord & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  // Type 7 uses zero-based rank (count - 1) * probability. Derive the integral part from
  // the exact binary32 significand product so rounding a large rank cannot change its bracket.
  let shift = 150u - max(exponent, 1u);
  let product = multiplyUint32Wide(count - 1u, significand);
  let integral = shiftRightUint64(product, shift);
  let remainder = subtractUint64(product, shiftLeftUint64(integral, shift));
  let lower = readSortedHeight(first + integral.y);
  if (all(remainder == vec2u(0u))) { return lower; }
  let upper = readSortedHeight(first + integral.y + 1u);
  if (lower == upper) { return lower; }
  // The smaller weight must be normal on the interpolation route. A device can
  // flush a subnormal weight even if its product with a height would be normal.
  if (shift > 126u && remainder.x == 0u && remainder.y < (1u << (shift - 126u))) {
    return getNaN();
  }
  let fraction = ldexp(uint64ToFloat(remainder), -i32(shift));
  var complement = 1.0 - fraction;
  if (fraction >= 0.5) {
    // The product uses fewer than 64 bits, so a weight of at least one half
    // guarantees that 2^shift fits. Subtract before converting either word to f32.
    let denominator = shiftLeftUint64(vec2u(0u, 1u), shift);
    let complementWords = subtractUint64(denominator, remainder);
    complement = ldexp(uint64ToFloat(complementWords), -i32(shift));
  }
  // Subtracting heights with opposite signs could overflow. With the same sign the
  // difference is bounded and anchoring at the closer endpoint retains small changes.
  if (lower < 0.0 && upper > 0.0) {
    return lower * complement + upper * fraction;
  }
  if (fraction <= 0.5) { return clamp(fma(upper - lower, fraction, lower), lower, upper); }
  return clamp(fma(lower - upper, complement, upper), lower, upper);
}`;

export function getPlotMetricsPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudPlotMetricsProps,
  sorted: PlotMetricsSortedRows | undefined
): GPUCommandNode<Parameters>[] {
  const {areas, parameters, output} = props;
  const groupCount = areas.length;
  const probabilityCount = parameters.length - 1;
  const returnClassCount = GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT;
  const binding = getWGSLKernelBinding;
  const sortedBindings = sorted
    ? [
        binding('segmentOffsets', sorted.segmentOffsets),
        binding('sortedHeights', sorted.sortedHeights)
      ]
    : [];
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-population`,
      operation: OPERATION,
      variant: 'population',
      invocationCount: groupCount,
      bindings: [
        ...sortedBindings,
        ...(sorted
          ? [{name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'areas', view: areas, type: 'u32', access: 'read'},
        binding('pointCountOut', output.pointCount, 'read_write'),
        binding('validityOut', output.validity, 'read_write'),
        binding('densityOut', output.pointDensity, 'read_write'),
        binding('coverOut', output.canopyCover, 'read_write')
      ],
      declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_BITS_WGSL}
${
  sorted
    ? `${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
${getBinarySearchWGSL('sortedHeights')}`
    : ''
}`,
      body: /* wgsl */ `
  var cover = getNaN();
  ${
    sorted
      ? `
  let first = segmentOffsets[segmentOffsetsOffset + index];
  let last = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let count = last - first;
  let thresholdWord = parameters[parametersOffset];
  if (count > 0u && isFiniteValueBits(thresholdWord)) {
    let thresholdKey = getZeroNormalizedOrderedKeyFromBits(thresholdWord);
    let firstAbove = upperBoundSortedHeights(first, last, thresholdKey);
    cover = f32(last - firstAbove) / f32(count);
  }`
      : 'let count = 0u;'
  }
  let areaWord = areas[areasOffset + index];
  var density = getNaN();
  // An area of at least count * 2^-127 bounds density at 2^127 before division.
  // Counts are exact f32 integers. For count == 1, encode the subnormal limit directly.
  var minimumAreaWord = 0u;
  if (count == 1u) {
    minimumAreaWord = 0x00400000u;
  } else if (count > 1u) {
    minimumAreaWord = bitcast<u32>(ldexp(f32(count) * 0.5, -126));
  }
  if (areaWord > 0u && areaWord < 0x7f800000u && areaWord >= minimumAreaWord) {
    var quotient: f32;
    if (areaWord < 0x800000u) {
      // Scale a positive subnormal area by 2^126 before dividing.
      let normalizedArea = ldexp(f32(areaWord), -23);
      quotient = ldexp(f32(count) / normalizedArea, 126);
    } else {
      quotient = f32(count) / bitcast<f32>(areaWord);
    }
    density = quotient;
  }
  pointCountOut[pointCountOutOffset + index] = count;
  validityOut[validityOutOffset + index] = u32(count > 0u);
  densityOut[densityOutOffset + index] = density;
  coverOut[coverOutOffset + index] = cover;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-percentiles`,
      operation: OPERATION,
      variant: 'percentiles',
      invocationCount: groupCount * probabilityCount,
      bindings: [
        ...sortedBindings,
        ...(sorted
          ? [{name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const]
          : []),
        binding('percentileOut', output.heightPercentile, 'read_write')
      ],
      declarations: /* wgsl */ `
${GET_NAN_WGSL}
${
  sorted
    ? `${PERCENTILE_WGSL}
const PROBABILITY_COUNT: u32 = ${probabilityCount}u;`
    : ''
}`,
      body: /* wgsl */ `
  ${
    sorted
      ? `var percentile = getNaN();
  let groupRow = index / PROBABILITY_COUNT;
  let probabilityRow = index % PROBABILITY_COUNT;
  let probabilityWord = parameters[parametersOffset + 1u + probabilityRow];
  let first = segmentOffsets[segmentOffsetsOffset + groupRow];
  let count = segmentOffsets[segmentOffsetsOffset + groupRow + 1u] - first;
  if (count > 0u && (probabilityWord <= 0x3f800000u || probabilityWord == 0x80000000u)) {
    percentile = interpolatePercentile(first, count, probabilityWord);
  }
  percentileOut[percentileOutOffset + index] = percentile;`
      : 'percentileOut[percentileOutOffset + index] = getNaN();'
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-return-ratios`,
      operation: OPERATION,
      variant: 'return-ratios',
      invocationCount: groupCount * returnClassCount,
      bindings: [
        ...(sorted?.returnCounts
          ? [
              binding('returnCounts', sorted.returnCounts),
              binding('segmentOffsets', sorted.segmentOffsets)
            ]
          : []),
        binding('returnRatioOut', output.returnRatio, 'read_write')
      ],
      declarations: GET_NAN_WGSL,
      body: /* wgsl */ `
  ${
    sorted?.returnCounts
      ? `var ratio = getNaN();
  let groupRow = index / ${returnClassCount}u;
  let count = segmentOffsets[segmentOffsetsOffset + groupRow + 1u] -
    segmentOffsets[segmentOffsetsOffset + groupRow];
  if (count > 0u) { ratio = f32(returnCounts[returnCountsOffset + index]) / f32(count); }
  returnRatioOut[returnRatioOutOffset + index] = ratio;`
      : 'returnRatioOut[returnRatioOutOffset + index] = getNaN();'
  }`
    })
  ];
}
