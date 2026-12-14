// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUPointPatternEnvelopeProps} from './gpu-point-pattern-envelope';

/** Seven radix digits or fewer, each with a histogram, scan and scatter. @internal */
export const POINT_PATTERN_RANK_LENGTH_SORT_NODE_ALLOWANCE = 64;

/** Build a competition rank for each complete vector of sorted two-sided midranks. @internal */
export function createPointPatternRankLengthNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPointPatternEnvelopeProps & {simulationCount: number},
  id: string,
  ordering: GraphDataView<'float32'>
) {
  const ordinateCount = props.observed.length;
  const curveCount = props.simulationCount + 1;
  const rankCount = ordinateCount * curveCount;
  // Doubled midranks are in [2, curveCount + 1]. Zero marks an invalid ordinate.
  const rankStride = curveCount + 2;
  const keyBits = Math.ceil(Math.log2(curveCount * rankStride));
  const keys = createTransientView(graph, `${id}-rank-length-keys`, 'uint32', rankCount);
  const payloads = createTransientView(graph, `${id}-rank-length-payloads`, 'uint32', rankCount);
  const orderedKeys = createTransientView(
    graph,
    `${id}-rank-length-ordered-keys`,
    'uint32',
    rankCount
  );
  const orderedPayloads = createTransientView(
    graph,
    `${id}-rank-length-ordered-payloads`,
    'uint32',
    rankCount
  );
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-rank-length-pointwise`,
      operation: 'GPUPointPatternEnvelope',
      variant: 'rank-length-pointwise',
      invocationCount: rankCount,
      bindings: [
        {name: 'observed', view: props.observed, type: 'f32', access: 'read'},
        {name: 'simulations', view: props.simulations, type: 'f32', access: 'read'},
        {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
        {name: 'payloads', view: payloads, type: 'u32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_FLOAT_WGSL}
${GET_ORDERED_KEY_WGSL}
fn getOrdinate(curve: u32, ordinate: u32) -> f32 {
  if (curve == ${props.simulationCount}u) { return observed[observedOffset + ordinate]; }
  return simulations[simulationsOffset + curve * ${ordinateCount}u + ordinate];
}
fn getRankOrdinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  // Signed zeros are one tie. Integer comparisons also distinguish stored subnormal ordinates.
  let canonicalBits = select(bits, 0u, (bits & 0x7fffffffu) == 0u);
  return getOrderedKey(bitcast<f32>(canonicalBits));
}`,
      body: `let curve = index / ${ordinateCount}u;
  let ordinate = index % ${ordinateCount}u;
  let current = getOrdinate(curve, ordinate);
  let currentKey = getRankOrdinateKey(current);
  var less = 0u;
  var greater = 0u;
  var equal = 0u;
  var valid = isFiniteFloat(current);
  for (var other = 0u; other < ${curveCount}u; other++) {
    let otherValue = getOrdinate(other, ordinate);
    valid = valid && isFiniteFloat(otherValue);
    let otherKey = getRankOrdinateKey(otherValue);
    less += select(0u, 1u, otherKey < currentKey);
    greater += select(0u, 1u, otherKey > currentKey);
    equal += select(0u, 1u, otherKey == currentKey);
  }
  let doubledRank = 2u * min(less, greater) + equal + 1u;
  keys[keysOffset + index] = curve * ${rankStride}u + select(0u, doubledRank, valid);
  payloads[payloadsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-rank-length-sort`,
      keys,
      values: payloads,
      outputKeys: orderedKeys,
      outputValues: orderedPayloads,
      algorithm: 'radix',
      keyBits
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-rank-length-order`,
      operation: 'GPUPointPatternEnvelope',
      variant: 'rank-length-order',
      invocationCount: curveCount,
      bindings: [
        {name: 'orderedKeys', view: orderedKeys, type: 'u32', access: 'read'},
        {name: 'ordering', view: ordering, type: 'f32', access: 'read_write'}
      ],
      declarations: `fn isEarlier(first: u32, second: u32) -> bool {
  let firstStart = orderedKeysOffset + first * ${ordinateCount}u;
  let secondStart = orderedKeysOffset + second * ${ordinateCount}u;
  let firstPrefix = first * ${rankStride}u;
  let secondPrefix = second * ${rankStride}u;
  // Compare sorted ranks, not the ordinate order or merely the number of minimum ranks.
  for (var ordinate = 0u; ordinate < ${ordinateCount}u; ordinate++) {
    let firstRank = orderedKeys[firstStart + ordinate] - firstPrefix;
    let secondRank = orderedKeys[secondStart + ordinate] - secondPrefix;
    if (firstRank != secondRank) { return firstRank < secondRank; }
  }
  return false;
}`,
      body: `// A nonfinite ordinate in any curve makes the corresponding rank zero for every curve.
  if (orderedKeys[orderedKeysOffset + index * ${ordinateCount}u] == index * ${rankStride}u) {
    ordering[orderingOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
    return;
  }
  var earlier = 0u;
  for (var other = 0u; other < ${curveCount}u; other++) {
    if (other != index && isEarlier(other, index)) { earlier++; }
  }
  // One-based scores leave zero available as the rejected-candidate sentinel.
  ordering[orderingOffset + index] = f32(earlier + 1u);`
    })
  ];
  return {nodes, orderedKeys, rankStride};
}
