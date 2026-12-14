// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  FOREST_DYADIC_COORDINATES_WGSL,
  FOREST_POINT_WORDS_WGSL
} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {
  GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE,
  POINT_SPANNING_FOREST_OPERATION
} from './point-spanning-forest-parameters';

/** Highest set bit after scaling. The largest possible squared separation stays below 2^126. */
const SCALED_COORDINATE_EXPONENT = 60;
/** The square of 2^-63, the smallest admitted quantum after scaling, is normal f32. */
const MAXIMUM_SEARCH_EXPONENT_SPAN = SCALED_COORDINATE_EXPONENT + 63;
const COORDINATE_BOUND_BITS = new Uint32Array(
  Float32Array.of(GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE).buffer
)[0];

/** Square grid with one cell per sixteen input rows before occupancy skew. */
export function getForestSearchGridSize(vertexCount: number): [number, number] {
  const axisLength = Math.ceil(Math.sqrt(vertexCount / 16));
  return [axisLength, axisLength];
}

/** Find a shared power-of-two scale on the GPU, preserving the raw coordinates for output weights. */
export function createForestPointCoordinateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  neighborCount: number
) {
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const scaledPositions = createTransientView(
    graph,
    `${id}-scaled-positions`,
    'float32x2',
    positions.length
  );
  // Low and high set-bit exponents, biased by 149, over the admitted coordinates.
  const exponentRange = createWordView('exponent-range', 2);
  const precisionLimited = createWordView('precision-limited', 1);
  const positionWords = {
    name: 'positions',
    view: positions,
    type: 'u32' as const,
    access: 'read' as const
  };
  const coordinateDeclarations = `${FOREST_DYADIC_COORDINATES_WGSL}${FOREST_POINT_WORDS_WGSL}
fn isPointInDomain(words: vec2<u32>) -> bool {
  return all((words & vec2<u32>(0x7fffffffu)) <= vec2<u32>(${COORDINATE_BOUND_BITS}u));
}`;
  appendKernel(
    'clear-exponents',
    1,
    [getWGSLKernelBinding('exponentRange', exponentRange, 'read_write')],
    'exponentRange[exponentRangeOffset] = NONE; exponentRange[exponentRangeOffset + 1u] = 0u;'
  );
  appendKernel(
    'measure-exponents',
    positions.length,
    [positionWords, getWGSLKernelBinding('exponentRange', exponentRange, 'atomic')],
    `let words = getPointWords(index);
if (!isPointInDomain(words)) { return; }
updateExponentRange(words.x);
updateExponentRange(words.y);`,
    `${coordinateDeclarations}
fn updateExponentRange(bits: u32) {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return; }
  let wordExponent = getWordExponent(bits);
  atomicMin(&exponentRange[exponentRangeOffset], wordExponent + countTrailingZeros(significand));
  atomicMax(&exponentRange[exponentRangeOffset + 1u], wordExponent + 31u - countLeadingZeros(significand));
}`
  );
  appendKernel(
    'scale-search-positions',
    positions.length,
    [
      positionWords,
      getWGSLKernelBinding('exponentRange', exponentRange),
      {name: 'scaledPositions', view: scaledPositions, type: 'u32', access: 'read_write'}
    ],
    `let words = getPointWords(index);
let word = scaledPositionsOffset + 2u * index;
if (!isPointInDomain(words)) {
  scaledPositions[word] = 0x7fc00000u;
  scaledPositions[word + 1u] = 0x7fc00000u;
  return;
}
let highest = exponentRange[exponentRangeOffset + 1u];
scaledPositions[word] = scaleCoordinate(words.x, highest);
scaledPositions[word + 1u] = scaleCoordinate(words.y, highest);`,
    `${coordinateDeclarations}
fn scaleCoordinate(bits: u32, highest: u32) -> u32 {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return 0u; }
  let exponent = i32(getWordExponent(bits)) - i32(highest) + ${SCALED_COORDINATE_EXPONENT}i;
  if (exponent + i32(31u - countLeadingZeros(significand)) < -126i) { return 0u; }
  // Normalize the mantissa before scaling so even the largest power itself stays finite.
  let magnitude = ldexp(ldexp(f32(significand), -23i), exponent + 23i);
  return bitcast<u32>(magnitude) | (bits & 0x80000000u);
}`
  );
  appendKernel(
    'check-search-precision',
    1,
    [
      getWGSLKernelBinding('exponentRange', exponentRange),
      getWGSLKernelBinding('precisionLimited', precisionLimited, 'read_write')
    ],
    `let lowest = exponentRange[exponentRangeOffset];
let highest = exponentRange[exponentRangeOffset + 1u];
precisionLimited[precisionLimitedOffset] = select(0u, 1u,
  ${neighborCount < positions.length - 1} && lowest != NONE && highest - lowest > ${MAXIMUM_SEARCH_EXPONENT_SPAN}u
);`
  );
  return {nodes, scaledPositions, exponentRange, precisionLimited};
}
