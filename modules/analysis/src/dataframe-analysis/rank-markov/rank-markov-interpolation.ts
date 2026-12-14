// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Two panel kernels plus a packed hierarchical scan over at most 2^31 observations. */
export const RANK_MARKOV_INTERPOLATION_COMMAND_NODE_ALLOWANCE = 16;

/** Fills interior gaps and leaves rows with missing endpoints out of the common panel. @internal */
export function createRankMarkovInterpolationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'float32'>,
  periodCount: number,
  mask: GraphDataView<'uint32'> | undefined,
  valid: GraphDataView<'uint32'>,
  interpolatedValues: GraphDataView<'float32'>
): GPUCommandNode<Parameters>[] {
  const rows = values.length / periodCount;
  const observed = createTransientView(graph, `${id}-observed`, 'uint32', values.length);
  const prefixes = createTransientView(
    graph,
    `${id}-observation-prefixes`,
    'uint32',
    values.length
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-interpolation-observed`,
      operation: 'GPURankMarkov',
      variant: 'interpolation-observed',
      invocationCount: values.length,
      bindings: [
        {name: 'values', view: values, type: 'f32', access: 'read'},
        ...(mask
          ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}]
          : []),
        {name: 'observed', view: observed, type: 'u32', access: 'read_write'},
        {name: 'valid', view: valid, type: 'u32', access: 'read_write'}
      ],
      declarations: IS_FINITE_BITS_WGSL,
      body: `let row = index / ${periodCount}u;
let period = index % ${periodCount}u;
let finite = isFiniteBits(values[valuesOffset + period * ${rows}u + row]);
observed[observedOffset + index] = u32(finite);
if (period == 0u) {
  let lastFinite = isFiniteBits(values[valuesOffset + ${values.length - rows}u + row]);
  valid[validOffset + row] = u32(finite && lastFinite${mask ? ' && mask[maskOffset + row] != 0u' : ''});
}`
    }),
    ...new GPUScan({
      id: `${id}-interpolation-scan`,
      input: observed,
      output: prefixes,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-interpolate-panel`,
      operation: 'GPURankMarkov',
      variant: 'interpolate-panel',
      invocationCount: values.length,
      bindings: [
        {name: 'values', view: values, type: 'f32', access: 'read'},
        {name: 'valid', view: valid, type: 'u32', access: 'read'},
        {name: 'prefixes', view: prefixes, type: 'u32', access: 'read'},
        {name: 'interpolatedValues', view: interpolatedValues, type: 'f32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_BITS_WGSL}
${getBinarySearchWGSL('prefixes')}
fn interpolateRankValue(first: f32, second: f32, distanceFromLeft: u32, distanceFromRight: u32) -> f32 {
  // Scale large endpoints down by 2^16. The distances sum to at most 65,535, so even
  // same-sign weighted sums stay below the finite f32 maximum with rounding headroom.
  let scaleDown = max(abs(first), abs(second)) > bitcast<f32>(0x777fffffu);
  let scaleExponent = select(0i, -16i, scaleDown);
  let scaledFirst = ldexp(first, scaleExponent);
  let scaledSecond = ldexp(second, scaleExponent);
  // Test both rounded products before summing, since fusing only one multiplication
  // into the sum could leave a residual when the two exact products cancel.
  let firstTerm = scaledFirst * f32(distanceFromRight);
  let secondTerm = scaledSecond * f32(distanceFromLeft);
  if (firstTerm == -secondTerm) { return 0.0; }
  let numerator = firstTerm + secondTerm;
  let mean = numerator / f32(distanceFromLeft + distanceFromRight);
  let boundedMean = clamp(mean, min(scaledFirst, scaledSecond), max(scaledFirst, scaledSecond));
  return ldexp(boundedMean, -scaleExponent);
}`,
      body: `let row = index % ${rows}u;
let period = index / ${rows}u;
var value = values[valuesOffset + index];
if (valid[validOffset + row] != 0u && !isFiniteBits(value)) {
  // The first index of this prefix plateau is the finite left endpoint. The first
  // larger prefix is the right endpoint. Both searches stay inside this row.
  let base = row * ${periodCount}u;
  let observedCount = prefixes[prefixesOffset + base + period];
  let left = lowerBoundPrefixes(base, base + period, observedCount) - base;
  let right = upperBoundPrefixes(base + period + 1u, base + ${periodCount}u, observedCount) - base;
  let first = values[valuesOffset + left * ${rows}u + row];
  let second = values[valuesOffset + right * ${rows}u + row];
  value = interpolateRankValue(first, second, period - left, right - period);
}
interpolatedValues[interpolatedValuesOffset + index] = value;`
    })
  ];
}
