// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInferenceRangeFixture,
  STANDARD_ERROR_RANGE_CASES,
  SUMMARY_RANGE_CASES
} from './mgwr-inference-range-fixtures';

it.each(SUMMARY_RANGE_CASES)('publishes $name on WebGPU', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {harness, nodes, inference} = createInferenceRangeFixture(
    device,
    scene.response,
    undefined,
    'fitted' in scene ? scene.fitted : undefined
  );
  const compiled = harness.submit(nodes);
  try {
    expect([...(await harness.read(inference.summary))]).toEqual([
      2,
      2,
      Math.fround(scene.variance),
      1
    ]);
    expect([...(await harness.read(inference.status))]).toEqual([scene.status]);
    if (scene.status === 2) {
      expect((await harness.read(inference.standardErrors)).every(Number.isNaN)).toBe(true);
      expect((await harness.read(inference.effectiveParameters)).every(Number.isNaN)).toBe(true);
    }
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});

it.each(STANDARD_ERROR_RANGE_CASES)('publishes a finite error for $name on WebGPU', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {harness, nodes, inference} = createInferenceRangeFixture(
    device,
    scene.response,
    scene.derivatives
  );
  const compiled = harness.submit(nodes);
  try {
    expect([...(await harness.read(inference.status))]).toEqual([0]);
    const error = (await harness.read(inference.standardErrors))[1];
    expect(Math.abs(error / scene.standardError - 1)).toBeLessThan(2e-6);
  } finally {
    compiled.destroy();
    harness.destroy();
  }
});
