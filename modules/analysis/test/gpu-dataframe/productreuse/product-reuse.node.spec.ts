// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getExactFloat32ProductWGSL} from '../../../src/analysis-core/kernels/exact-float32-product-wgsl';
import {STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL} from '../../../src/dataframe-analysis/streaming-window/streaming-window-float-accumulator';
import {VOLUME_ISOSURFACE_EXACT_WGSL} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-exact-wgsl';
import {getFloatBits} from '../streaming-window-float/streaming-window-float-oracle';
import {
  getVolumeProductSums,
  getVolumeSaddleDecisions,
  getWindowWords,
  VOLUME_CARRY_FACTOR,
  VOLUME_FACTOR
} from './product-reuse-reference';

it('uses the shared product widths and retains the consumer entry points', () => {
  expect(STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL).toContain(getExactFloat32ProductWGSL(18));
  expect(STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL).toContain(
    'addExactFloat32Product(sumOfSquares, bits, bits, 1u, false);'
  );
  expect(STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL).toContain('fn roundWindowAccumulator(');
  expect(VOLUME_ISOSURFACE_EXACT_WGSL).toContain(getExactFloat32ProductWGSL(19));
  expect(VOLUME_ISOSURFACE_EXACT_WGSL).toMatch(
    /addExactFloat32Product\(accumulator, bitcast<u32>\(multiplicand\), bitcast<u32>\(multiplier\),\s+factor, negate\);/
  );
  expect(VOLUME_ISOSURFACE_EXACT_WGSL).toContain('fn getVolumeIntegerMagnitude(');
});

it('rounds cancelling observations, subnormal squares and a square with low product bits', () => {
  const expected = [
    [getFloatBits(3), getFloatBits(6.5)],
    [getFloatBits(0.75), getFloatBits(2 ** 121)],
    [0, 0],
    [getFloatBits(2 ** -75), 0],
    [0x80000001, 1],
    [getFloatBits(1), getFloatBits(1)],
    [0x3f800001, 0x3f800002]
  ];
  expect(getWindowWords()).toEqual(expected.flat());
});

it('distinguishes both signs of a near tie from the canonical zero determinant', () => {
  expect(getVolumeSaddleDecisions()).toEqual([0, 1, 1, 1]);
});

it('computes factored sums with negative borrow and a carry into the high product word', () => {
  const maximumSignificand = (1n << 24n) - 1n;
  const factoredMaximumSquare = (maximumSignificand ** 2n * BigInt(VOLUME_FACTOR)) << 506n;
  const factoredCarrySignificand = maximumSignificand ** 2n * BigInt(VOLUME_CARRY_FACTOR);
  expect(factoredCarrySignificand >> 64n).toBe(2n);
  expect(getVolumeProductSums()).toEqual([
    2n << 298n,
    1n << 149n,
    1n - factoredMaximumSquare,
    factoredCarrySignificand << 252n
  ]);
});
