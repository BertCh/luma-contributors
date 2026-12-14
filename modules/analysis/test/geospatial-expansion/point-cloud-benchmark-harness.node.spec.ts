// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {getGPUCommandGraphAdapterIdentity} from '@luma.gl/graph/api/diagnostics';
import {expect, it, vi} from 'vitest';
import {
  calibrateNeighborhoodStrategies,
  measurePointCloudGraph
} from './point-cloud-benchmark-harness';

/** Fake the submission boundary only. Both diagnostics use the installed graph implementation. */
function createFixture(durations: number[] | null) {
  const querySet = {destroy: vi.fn()};
  const destroyGraph = vi.fn();
  const submit = vi.fn();
  const validate = vi.fn(async () => {});
  const device = {
    features: new Set(durations ? ['timestamp-query'] : []),
    handle: {queue: {onSubmittedWorkDone: async () => {}}},
    createQuerySet: () => querySet,
    createCommandEncoder: ({timeProfilingQuerySet}: {timeProfilingQuerySet?: unknown}) => ({
      profiled: timeProfilingQuerySet === querySet,
      finish: () => ({})
    }),
    submit
  } as unknown as Device;
  let reads = 0;
  const graph = {
    compile: () => ({
      id: 'fixture',
      stats: {nodeOrder: ['build', 'neighborhoods']},
      capabilities: {timestampQueries: Boolean(durations)},
      encode({profiled}: {profiled: boolean}) {
        const nodes = ['build', 'neighborhoods'].map(id => ({
          id,
          type: 'compute',
          cpuEncodeTimeMilliseconds: 1,
          hasGPUTimestamps: profiled
        }));
        const stats = {cpuEncodeTimeMilliseconds: 2, nodes};
        return {
          stats,
          async readTimings() {
            const duration = durations?.[reads++];
            if (!profiled || duration === undefined) throw new Error('Unexpected timestamp read');
            return {
              ...stats,
              gpuTimeMilliseconds: 100 + duration,
              nodes: nodes.map(node => ({
                ...node,
                gpuTimeMilliseconds: node.id === 'build' ? 100 : duration
              }))
            };
          }
        };
      },
      destroy: destroyGraph
    })
  } as unknown as GPUCommandGraph;
  const run = () =>
    measurePointCloudGraph(device, graph, validate, {warmupCount: 1, sampleCount: 2});
  return {
    run,
    submitted: submit,
    validate,
    reads: () => reads,
    destroyGraph,
    destroyQueries: querySet.destroy
  };
}

it('shares one timestamp read per profiled encoding and excludes warmups from node summaries', async () => {
  const fixture = createFixture([500, 5, 3]);
  const report = await fixture.run();
  expect(fixture.submitted).toHaveBeenCalledTimes(7);
  expect(fixture.validate).toHaveBeenCalledTimes(3);
  expect(fixture.reads()).toBe(3);
  expect(report.wallSamples).toHaveLength(2);
  expect(report.profileSamples?.map(sample => sample.nodes[1].gpuTimeMilliseconds)).toEqual([5, 3]);
  expect(report.profileSummary).toMatchObject({
    encodingCount: 2,
    totals: {gpu: {sampleCount: 2, p50Milliseconds: 103, p95Milliseconds: 105}},
    nodes: [
      {id: 'build', cpu: {sampleCount: 2}},
      {id: 'neighborhoods', gpu: {sampleCount: 2, p50Milliseconds: 3, p95Milliseconds: 5}}
    ]
  });
  expect(fixture.destroyQueries).toHaveBeenCalledOnce();
  expect(fixture.destroyGraph).toHaveBeenCalledOnce();
});

it('keeps wall measurements without timestamp support and fails cleanly on a rejected profile read', async () => {
  const unsupported = createFixture(null);
  expect(await unsupported.run()).toMatchObject({profileSamples: null, profileSummary: null});
  expect(unsupported.submitted).toHaveBeenCalledTimes(4);
  expect(unsupported.reads()).toBe(0);
  const incomplete = createFixture([500]);
  await expect(incomplete.run()).rejects.toThrow(/fixture sample 0/);
  expect(incomplete.destroyQueries).toHaveBeenCalledOnce();
  expect(incomplete.destroyGraph).toHaveBeenCalledOnce();
});

it('calibrates only the neighborhood kernel with paired positive GPU samples', async () => {
  const device = new NullDevice({});
  try {
    const adapter = getGPUCommandGraphAdapterIdentity(device);
    const serial = await createFixture([1, 4, 6]).run();
    const cooperative = await createFixture([100, 2, 4]).run();
    const compare = (candidate: typeof cooperative) =>
      calibrateNeighborhoodStrategies(adapter, 'workload', 64, {serial, cooperative: candidate});
    expect(compare(cooperative)?.selection).toMatchObject({
      reason: 'calibrated',
      variant: 'cooperative',
      estimatedDurationMilliseconds: 3,
      sampleCount: 2
    });
    expect(compare(serial)?.selection).toBeNull();
    expect(compare(await createFixture([1, 0, 2]).run())).toBeNull();
    expect(compare(await createFixture(null).run())).toBeNull();
  } finally {
    device.destroy();
  }
});
