// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getGPUNetworkAccessibilityParameterValues} from '../../../src/gpu-network/network-accessibility/gpu-network-accessibility';

it.each([
  2 ** -160,
  2 ** 130,
  Infinity
])('F9 rejects power floors that encode outside the float32 domain (%s)', minimumCost => {
  expect(() =>
    getGPUNetworkAccessibilityParameterValues({
      threshold: Infinity,
      decay: 'power',
      beta: 1,
      minimumCost
    })
  ).toThrow(/^GPUNetworkAccessibility minimumCost must be a finite number/);
});

it('F9 accepts the smallest positive float32 floor and an unbounded threshold', () => {
  const packed = getGPUNetworkAccessibilityParameterValues({
    threshold: Infinity,
    decay: 'power',
    beta: 1,
    minimumCost: 2 ** -149
  });
  expect(packed[0]).toBe(Infinity);
  expect(new Uint32Array(packed.buffer)[3]).toBe(1);
});

it('F9 preserves the packed words of ordinary accessibility parameters', () => {
  const packed = getGPUNetworkAccessibilityParameterValues({
    threshold: 0.7,
    decay: 'power',
    beta: 0.3,
    minimumCost: 0.2
  });
  expect(new Uint32Array(packed.buffer)).toEqual(
    new Uint32Array(Float32Array.of(0.7, 2, 0.3, 0.2).buffer)
  );
});
