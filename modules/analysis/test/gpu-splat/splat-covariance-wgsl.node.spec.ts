// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getSplatCovarianceValues,
  getSplatRotationMatrixValues,
  isSplatRowValid
} from '../../src/splat-analysis/operations/splat-covariance-wgsl';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {
  createSplatCovarianceProbeNode,
  SPLAT_COVARIANCE_PROBE_INPUT_STRIDE,
  SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE
} from './splat-covariance-wgsl-probe';

it('parses and audits the probe with all foundation covariance functions', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const inputs = createTransientView(
      graph,
      'inputs',
      'float32',
      SPLAT_COVARIANCE_PROBE_INPUT_STRIDE
    );
    const values = createTransientView(
      graph,
      'values',
      'float32',
      SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE
    );
    const flags = createTransientView(graph, 'flags', 'uint32', 1);
    const {configurations} = getParsedKernelSources([
      createSplatCovarianceProbeNode(graph, inputs, values, flags)
    ]);
    expect(configurations).toHaveLength(1);
    const {source, constants} = configurations[0];
    expect(auditWGSLModule(source, constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('matches the hand-calculated rotation and covariance for a non-unit quarter turn', () => {
  // A covariance of diag(4, 9, 16) rotated about z swaps the first two variances.
  // Interpreting [w, x, y, z] as [x, y, z, w] also gives a rotation, but about the wrong axis.
  const rotation = getSplatRotationMatrixValues([7, 0, 0, 7]);
  const covariance = getSplatCovarianceValues([2, 3, 4], [7, 0, 0, 7]);
  for (const [actual, expected, name] of [
    [rotation, [0, -1, 0, 1, 0, 0, 0, 0, 1], 'rotation'],
    [covariance, [9, 0, 0, 0, 4, 0, 0, 0, 16], 'covariance']
  ] as const) {
    for (const [entry, value] of actual.entries()) {
      // Absolute 1e-12, including zero entries. A nonfinite error fails the bound.
      expect(
        Math.abs(value - expected[entry]),
        `${name} entry ${entry}: ${value}`
      ).toBeLessThanOrEqual(1e-12);
    }
  }
  for (const invalid of [0, NaN, Infinity]) {
    expect(getSplatRotationMatrixValues([invalid, 0, 0, 0])).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
});

it.each([
  [
    [1, 1, 0, 0],
    [2 ** 16, 1, 2 ** -20],
    [4, 8]
  ],
  [
    [1, 0, -1, 0],
    [1, 2 ** -20, 2 ** 16],
    [0, 8]
  ],
  [
    [1, 0, 0, 1],
    [2 ** -20, 2 ** 16, 1],
    [0, 4]
  ]
] as const)('preserves zero shear in the host covariance for quarter turn %j', (rotation, diagonal, zeroEntries) => {
  const axes = getSplatRotationMatrixValues(rotation);
  for (const index of zeroEntries) {
    expect(axes[index]).toBe(0);
  }
  const covariance = getSplatCovarianceValues([256, 1 / 1024, 1], rotation);
  for (const index of [1, 2, 3, 5, 6, 7]) {
    expect(covariance[index], `cross covariance at word ${index}`).toBe(0);
  }
  for (const [axis, variance] of diagonal.entries()) {
    // The normalized axis and its square accumulate at most a few float64 roundoffs.
    expect(Math.abs(covariance[axis * 4] - variance)).toBeLessThanOrEqual(
      4 * Number.EPSILON * variance
    );
  }
});

it('validates the values actually encodable in float32, including subnormals and signed zero', () => {
  const position = [0, 0, 0] as const;
  const scale = [1, 1, 1] as const;
  const smallestFloat32 = 2 ** -149;
  expect(isSplatRowValid(position, scale, [smallestFloat32, 0, 0, 0], 1)).toBe(true);
  expect(isSplatRowValid(position, scale, [smallestFloat32 / 4, 0, 0, 0], 1)).toBe(false);
  expect(isSplatRowValid(position, scale, [1, 0, 0, 0], 1 + 2 ** -25)).toBe(true);
  expect(isSplatRowValid(position, scale, [1, 0, 0, 0], -0)).toBe(true);
  expect(isSplatRowValid(position, scale, [1, 0, 0, 0], -smallestFloat32)).toBe(false);
  expect(isSplatRowValid(position, [2 ** 64, 2, 1], [1, 0, 0, 0], 1)).toBe(true);
});

it.each([
  [[1, 5, 5, 7], 8],
  [[1, 7, 5, 5], 0]
] as const)('recovers an exact zero from the unequal square pairs of %j', (rotation, diagonal) => {
  expect(getSplatRotationMatrixValues(rotation)[diagonal]).toBe(0);
});

it.each([
  [
    [1, 0, 0, 1],
    [0, 4]
  ],
  [
    [2, 3, 2, 3],
    [0, 8]
  ],
  [[1, 2, 3, 5], []]
] as const)('preserves each unaffected host rotation word for %j', (rotation, replaced) => {
  // The normalization and matrix from e16746b74, including operation order.
  const largest = Math.max(...rotation.map(Math.abs));
  const scaled = rotation.map(component => component / largest);
  const length = Math.hypot(...scaled);
  const [w, x, y, z] = scaled.map(component => component / length);
  const expected = [
    1 - 2 * (y * y + z * z),
    2 * (x * y - w * z),
    2 * (x * z + w * y),
    2 * (x * y + w * z),
    1 - 2 * (x * x + z * z),
    2 * (y * z - w * x),
    2 * (x * z - w * y),
    2 * (y * z + w * x),
    1 - 2 * (x * x + y * y)
  ];
  for (const word of replaced) expected[word] = 0;
  expect(getSplatRotationMatrixValues(rotation)).toEqual(expected);
});
