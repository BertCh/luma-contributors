// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import {definePipeline, PipelineRuntime} from '../src/core/pipeline';
import {withPipelineRecord} from '../src/records';

const device = {type: 'webgpu', info: {vendor: 'test-adapter'}} as Device;

function fixture(domain = 'gpu-spatial-analysis', id = 'neighbors') {
  const readAsync = vi.fn();
  const column = {readAsync};
  const destroy = vi.fn();
  const run = vi.fn(() => column);
  const operation = definePipeline<{version: string}, {radius: number}, typeof column>({
    setupKey: setup => [setup.version],
    inputKey: input => [input.radius],
    create: () => ({run, destroy})
  });
  const recorded = withPipelineRecord(operation, {
    domain,
    id,
    describe: (setup, input) => ({
      datasetVersion: setup.version,
      seed: 0,
      parameters: {radius: input.radius}
    })
  });
  return {recorded, run, destroy, column};
}

it('records reproducible scalar metadata independently of mutable GPU outputs', async () => {
  const {recorded, column, run} = fixture();
  const session = await recorded.create(device, {version: 'stations-v2'});
  try {
    const first = await session.run({radius: 20});
    const repeat = await session.run({radius: 20});
    const changed = await session.run({radius: 25});
    expect(first.output).toBe(column);
    expect(first.record.runId).toEqual(repeat.record.runId);
    expect(first.record.executionId).not.toEqual(repeat.record.executionId);
    expect(changed.record.runId).not.toEqual(first.record.runId);
    expect(first.record.adapter.vendor).toBe('test-adapter');
    expect(first.record.parameters).toEqual({radius: 20});
    expect(first.record.seed).toBe(0);
    expect(validateGPUComputationRecord(JSON.parse(JSON.stringify(first.record))).valid).toBe(true);
    await expect(session.run({radius: Number.NaN})).rejects.toThrow('parameters');
    expect(run).toHaveBeenCalledTimes(3);
    expect(column.readAsync).not.toHaveBeenCalled();
  } finally {
    session.destroy();
  }
});

it('distinguishes comparison IDs when the same delimiter appears in different identity fields', async () => {
  const setup = {version: 'stations-v2'};
  const first = await fixture('city:network', 'cost').recorded.create(device, setup);
  const second = await fixture('city', 'network:cost').recorded.create(device, setup);
  try {
    const input = {radius: 20};
    const {record: firstRecord} = await first.run(input);
    const {record: secondRecord} = await second.run(input);
    expect(firstRecord.runId).not.toBe(secondRecord.runId);
    expect(validateGPUComputationRecord(firstRecord).valid).toBe(true);
    expect(validateGPUComputationRecord(secondRecord).valid).toBe(true);
  } finally {
    first.destroy();
    second.destroy();
  }
});

it('shares the recorded execution across equal subscriptions and releases the original session', async () => {
  const {recorded, destroy, run} = fixture();
  const runtime = new PipelineRuntime(device);
  const observe = () =>
    runtime.observe(recorded, {version: 'stations-v2'}, {radius: 20}, 'onChange');
  const first = observe();
  const second = observe();
  const releaseFirst = first.subscribe(vi.fn());
  const releaseSecond = second.subscribe(vi.fn());
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(first.getSnapshot().status).toBe('ready');
  expect(first.getSnapshot().result?.record).toBe(second.getSnapshot().result?.record);
  expect(run).toHaveBeenCalledOnce();
  releaseFirst();
  releaseSecond();
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(destroy).toHaveBeenCalledOnce();
});
