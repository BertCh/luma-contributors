// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {executeCommandNodesOnCPU} from '../segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createInferenceRangeFixture,
  STANDARD_ERROR_RANGE_CASES,
  SUMMARY_RANGE_CASES
} from './mgwr-inference-range-fixtures';

it('checks the exact integer distance of the fitted fixture below the overflow midpoint', () => {
  const dominant = 8191n << 51n;
  const firstTail = 91n << 51n;
  const secondTail = 90n << 51n;
  const squares = (dominant - 1n) ** 2n + firstTail ** 2n + secondTail ** 2n;
  const midpoint = (1n << 128n) - (1n << 103n);
  expect(midpoint - squares).toBe(36888984547791732735n);
  expect(squares).toBeGreaterThan((1n << 128n) - (1n << 104n));
});

it.each(SUMMARY_RANGE_CASES)('rounds $name in the emitted inference summary', scene => {
  const device = createNullWebGPUDevice();
  const {harness, memory, nodes, inference} = createInferenceRangeFixture(
    device,
    scene.response,
    undefined,
    'fitted' in scene ? scene.fitted : undefined
  );
  try {
    executeCommandNodesOnCPU(nodes, memory);
    expect([...memory.readFloat32(inference.summary)]).toEqual([
      2,
      2,
      Math.fround(scene.variance),
      1
    ]);
    expect([...memory.readUint32(inference.status)]).toEqual([scene.status]);
    if (scene.status === 2) {
      expect(memory.readFloat32(inference.standardErrors).every(Number.isNaN)).toBe(true);
      expect(memory.readFloat32(inference.effectiveParameters).every(Number.isNaN)).toBe(true);
    }
  } finally {
    harness.destroy();
    device.destroy();
  }
});

it.each(STANDARD_ERROR_RANGE_CASES)('publishes a finite error for $name', scene => {
  const device = createNullWebGPUDevice();
  const {harness, memory, nodes, inference} = createInferenceRangeFixture(
    device,
    scene.response,
    scene.derivatives
  );
  try {
    executeCommandNodesOnCPU(nodes, memory);
    expect([...memory.readUint32(inference.status)]).toEqual([0]);
    expect(memory.readFloat32(inference.standardErrors)[1]).toBe(Math.fround(scene.standardError));
  } finally {
    harness.destroy();
    device.destroy();
  }
});

it('retains the old float32 summary and standard error words for ordinary inputs', () => {
  const device = createNullWebGPUDevice();
  const response = [1.375, -0.7, 0.182];
  const derivatives = [0.23, 0.65, -0.91];
  const {harness, memory, nodes, inference} = createInferenceRangeFixture(
    device,
    response,
    derivatives
  );
  try {
    executeCommandNodesOnCPU(nodes, memory);
    const round = Math.fround;
    const oldSumSquares = (values: number[]) =>
      values.reduce((sum, value) => round(sum + round(round(value) ** 2)), 0);
    const oldVariance = oldSumSquares(response); // One residual degree of freedom.
    const oldErrors = [1, oldSumSquares(derivatives), 1, 0, 0, 0].map(sum =>
      round(Math.sqrt(round(sum * oldVariance)))
    );
    const words = (values: number[]) => new Uint32Array(Float32Array.from(values).buffer);
    expect(memory.readUint32(inference.summary)).toEqual(words([2, 2, oldVariance, 1]));
    expect(memory.readUint32(inference.standardErrors)).toEqual(words(oldErrors));
    expect(memory.readUint32(inference.effectiveParameters)).toEqual(words([2, 0]));
    expect([...memory.readUint32(inference.status)]).toEqual([0]);
  } finally {
    harness.destroy();
    device.destroy();
  }
});
