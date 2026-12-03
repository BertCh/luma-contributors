// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {decimateGaussianOnCPU, gradientOnCPU} from './registration-pyramid-reference';

it('averages four symmetric reflected samples at the center of a 2×2 grid', () => {
  const values = Float32Array.of(-2, 4, 10, 20);
  expect(decimateGaussianOnCPU({width: 2, height: 2, values}, 1, 1).values[0]).toBe(8);
  values[3] = NaN;
  expect(decimateGaussianOnCPU({width: 2, height: 2, values}, 1, 1).values[0]).toBeNaN();
});

it('keeps a valid center when the missing neighbor has zero decimation weight', () => {
  const image = {width: 3, height: 1, values: Float32Array.of(NaN, 7, NaN)};
  expect(decimateGaussianOnCPU(image, 1, 1).values[0]).toBe(7);
});

it('differentiates a nonsquare pixel ramp in column, row order at edges and in the interior', () => {
  const values = Float32Array.of(0, 3, 6, -2, 1, 4, -4, -1, 2, -6, -3, 0);
  expect(Array.from(gradientOnCPU({width: 3, height: 4, values}))).toEqual(
    Array.from({length: 12}, () => [3, -2]).flat()
  );
  values[1] = NaN;
  const gradient = gradientOnCPU({width: 3, height: 4, values});
  expect(Array.from(gradient.slice(6, 12))).toEqual([3, -2, NaN, NaN, 3, -2]);
});
