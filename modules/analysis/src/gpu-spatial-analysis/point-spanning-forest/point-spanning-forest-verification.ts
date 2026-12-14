// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  FOREST_DYADIC_COORDINATES_WGSL,
  FOREST_POINT_WORDS_WGSL
} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {FOREST_EDGE_ENDPOINTS_WGSL} from './point-spanning-forest-kernels';
import {POINT_SPANNING_FOREST_OPERATION} from './point-spanning-forest-parameters';

type WordView = GraphDataView<'uint32'>;

/** Coordinates fit signed 30-bit magnitudes. Two signed differences square and sum in 63 bits. */
const MAXIMUM_CERTIFICATE_EXPONENT_SPAN = 29;

/** Read and compare exact squared distances in lattice units, with no float32 rounding. */
const EXACT_LATTICE_DISTANCE_WGSL = /* wgsl */ `
${UINT64_WGSL}
${FOREST_DYADIC_COORDINATES_WGSL}
${FOREST_POINT_WORDS_WGSL}

fn getLatticeCoordinate(bits: u32) -> i32 {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return 0i; }
  let shift = i32(getWordExponent(bits)) - i32(verificationState[verificationStateOffset + 3u]);
  var magnitude = significand;
  if (shift < 0i) { magnitude >>= u32(-shift); }
  else { magnitude <<= u32(shift); }
  return select(i32(magnitude), -i32(magnitude), (bits & 0x80000000u) != 0u);
}

fn getSquaredLatticeDistance(first: u32, second: u32) -> vec2<u32> {
  let firstWords = getPointWords(first);
  let secondWords = getPointWords(second);
  let deltaX = u32(abs(getLatticeCoordinate(firstWords.x) - getLatticeCoordinate(secondWords.x)));
  let deltaY = u32(abs(getLatticeCoordinate(firstWords.y) - getLatticeCoordinate(secondWords.y)));
  return addUint64(multiplyUint32Wide(deltaX, deltaX), multiplyUint32Wide(deltaY, deltaY));
}
`;

const READ_EXACT_KEYS_WGSL = /* wgsl */ `
fn readExactWeight(edge: u32) -> vec2<u32> {
  let word = exactKeysOffset + 2u * edge;
  return vec2<u32>(exactKeys[word], exactKeys[word + 1u]);
}
fn readRadiusSquared() -> vec2<u32> {
  return vec2<u32>(verificationState[verificationStateOffset + 1u], verificationState[verificationStateOffset + 2u]);
}
`;

/**
 * For each pair within the radius, test whether the forest joins it using exact squared distances
 * no greater than the pair's. A nonmonotone exact order disables the approximate-rank tree probe.
 */
export function createForestVerificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    vertexCount: number;
    nodeCount: number;
    positions: GraphDataView<'float32x2'>;
    parameters: GraphDataView<'float32'>;
    parents: WordView;
    exponentRange: WordView;
    compactRanks: WordView;
    total: WordView;
    endpoints: WordView;
    sortedIndices: WordView;
    invalidCount: WordView;
  }
) {
  const {
    id,
    vertexCount,
    nodeCount,
    positions,
    parameters,
    parents,
    exponentRange,
    compactRanks,
    total,
    endpoints,
    sortedIndices,
    invalidCount
  } = props;
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const levels = Math.max(1, Math.ceil(Math.log2(nodeCount)));
  const maximumForestEdges = Math.max(1, nodeCount - vertexCount);
  const exactKeys = createWordView('exact-keys', 2 * maximumForestEdges);
  const ancestors = createWordView('ancestors', nodeCount * levels);
  // Admissibility, squared radius (high and low), lattice exponent biased by 149, radius coverage.
  const verificationState = createWordView('state', 5);
  const violation = createWordView('violation', 1);
  const stateBinding = getWGSLKernelBinding('verificationState', verificationState);
  const positionWords = {
    name: 'positions',
    view: positions,
    type: 'u32' as const,
    access: 'read' as const
  };
  appendKernel(
    'prepare-exact-radius',
    1,
    [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      getWGSLKernelBinding('exponentRange', exponentRange),
      getWGSLKernelBinding('invalidCount', invalidCount),
      getWGSLKernelBinding('verificationState', verificationState, 'read_write'),
      getWGSLKernelBinding('violation', violation, 'read_write')
    ],
    `verificationState[verificationStateOffset] = 0u;
verificationState[verificationStateOffset + 4u] = 0u;
violation[violationOffset] = 0u;
let radiusBits = parameters[parametersOffset + 1u];
let radius = select(radiusBits, 0u, radiusBits == 0x80000000u);
let lowest = exponentRange[exponentRangeOffset];
let highest = exponentRange[exponentRangeOffset + 1u];
if (radius >= 0x7f800000u || invalidCount[invalidCountOffset] != 0u ||
    (lowest != NONE && highest - lowest > ${MAXIMUM_CERTIFICATE_EXPONENT_SPAN}u)) { return; }
let quantum = select(lowest, 149u, lowest == NONE);
let radiusSquared = getRadiusSquared(radius, quantum);
verificationState[verificationStateOffset] = 1u;
verificationState[verificationStateOffset + 1u] = radiusSquared.x;
verificationState[verificationStateOffset + 2u] = radiusSquared.y;
verificationState[verificationStateOffset + 3u] = quantum;`,
    `${UINT64_WGSL}
${FOREST_DYADIC_COORDINATES_WGSL}
fn getRadiusSquared(radius: u32, quantum: u32) -> vec2<u32> {
  let significand = getWordSignificand(radius);
  if (significand == 0u) { return vec2<u32>(0u); }
  let square = multiplyUint32Wide(significand, significand);
  let shift = 2i * (i32(getWordExponent(radius)) - i32(quantum));
  if (shift < 0i) { return shiftRightUint64(square, u32(-shift)); }
  let bitLength = select(32u - countLeadingZeros(square.y), 64u - countLeadingZeros(square.x), square.x != 0u);
  if (bitLength + u32(shift) > 64u) { return vec2<u32>(0xffffffffu); }
  return shiftLeftUint64(square, u32(shift));
}`
  );
  appendKernel(
    'exact-edge-keys',
    maximumForestEdges,
    [
      positionWords,
      stateBinding,
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('compactRanks', compactRanks),
      getWGSLKernelBinding('sortedIndices', sortedIndices),
      getWGSLKernelBinding('endpoints', endpoints),
      getWGSLKernelBinding('exactKeys', exactKeys, 'read_write')
    ],
    `if (index >= total[totalOffset] || verificationState[verificationStateOffset] == 0u) { return; }
let rank = compactRanks[compactRanksOffset + index];
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + rank]];
let squared = getSquaredLatticeDistance(getLowerEndpoint(endpointsKey), getHigherEndpoint(endpointsKey));
exactKeys[exactKeysOffset + 2u * index] = squared.x;
exactKeys[exactKeysOffset + 2u * index + 1u] = squared.y;`,
    `${EXACT_LATTICE_DISTANCE_WGSL}${FOREST_EDGE_ENDPOINTS_WGSL}`
  );
  appendKernel(
    'check-exact-edge-order',
    maximumForestEdges,
    [
      stateBinding,
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('exactKeys', exactKeys),
      getWGSLKernelBinding('violation', violation, 'atomic')
    ],
    `if (index == 0u || index >= total[totalOffset] || verificationState[verificationStateOffset] == 0u) { return; }
if (isLessUint64(readExactWeight(index), readExactWeight(index - 1u))) {
  atomicOr(&violation[violationOffset], 1u);
}`,
    `${UINT64_WGSL}${READ_EXACT_KEYS_WGSL}`
  );
  appendKernel(
    'check-radius-coverage',
    1,
    [
      getWGSLKernelBinding('verificationState', verificationState, 'read_write'),
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('exactKeys', exactKeys)
    ],
    `if (verificationState[verificationStateOffset] == 0u) { return; }
let forestEdges = total[totalOffset];
var coversMaximum = true;
if (forestEdges > 0u) {
  coversMaximum = isLessOrEqualUint64(readExactWeight(forestEdges - 1u), readRadiusSquared());
}
verificationState[verificationStateOffset + 4u] = u32(coversMaximum);`,
    `${UINT64_WGSL}${READ_EXACT_KEYS_WGSL}`
  );
  appendKernel(
    'seed-ancestors',
    nodeCount,
    [
      getWGSLKernelBinding('parents', parents),
      getWGSLKernelBinding('ancestors', ancestors, 'read_write')
    ],
    `let parent = parents[parentsOffset + index];
ancestors[ancestorsOffset + index] = select(parent, index, parent == NONE);`
  );
  for (let level = 1; level < levels; level++) {
    const previousOffset = nodeCount * (level - 1);
    const currentOffset = nodeCount * level;
    appendKernel(
      `lift-ancestors-${level}`,
      nodeCount,
      [getWGSLKernelBinding('ancestors', ancestors, 'read_write')],
      `let previous = ancestors[ancestorsOffset + ${previousOffset}u + index];
ancestors[ancestorsOffset + ${currentOffset}u + index] =
  ancestors[ancestorsOffset + ${previousOffset}u + previous];`
    );
  }
  appendKernel(
    'check-radius-cut',
    vertexCount * vertexCount,
    [
      positionWords,
      stateBinding,
      getWGSLKernelBinding('ancestors', ancestors),
      getWGSLKernelBinding('exactKeys', exactKeys),
      getWGSLKernelBinding('violation', violation, 'atomic')
    ],
    `let first = index / ${vertexCount}u;
let second = index % ${vertexCount}u;
if (first >= second || verificationState[verificationStateOffset] == 0u || atomicLoad(&violation[violationOffset]) != 0u) { return; }
let squaredDistance = getSquaredLatticeDistance(first, second);
if (isLessOrEqualUint64(squaredDistance, readRadiusSquared()) &&
    getCutRoot(first, squaredDistance) != getCutRoot(second, squaredDistance)) {
  atomicOr(&violation[violationOffset], 1u);
}`,
    `${EXACT_LATTICE_DISTANCE_WGSL}${READ_EXACT_KEYS_WGSL}
fn getCutRoot(vertex: u32, cutoff: vec2<u32>) -> u32 {
  var root = vertex;
  for (var remaining = ${levels}u; remaining > 0u; remaining--) {
    let ancestor = ancestors[ancestorsOffset + (remaining - 1u) * ${nodeCount}u + root];
    if (ancestor >= ${vertexCount}u &&
        isLessOrEqualUint64(readExactWeight(ancestor - ${vertexCount}u), cutoff)) {
      root = ancestor;
    }
  }
  return root;
}`
  );
  return {nodes, verificationState, violation};
}
