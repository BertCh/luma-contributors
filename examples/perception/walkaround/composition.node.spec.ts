// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import * as timing from '@luma-contributors/analysis/computation-record';
import {expect, it, vi} from 'vitest';
import {WalkaroundPipeline} from './src/pipeline';
import {WalkaroundGraph} from './src/resources';

it('attributes the recorded durations to the replay compute passes and keeps the latest sample', async () => {
  const device = new NullDevice({});
  // Only graph declaration is real in this test. Compile and queue submission are intercepted.
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxStorageBuffersPerShaderStage: 12,
    maxBindingsPerBindGroup: 1000,
    maxBindGroups: 4,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeWorkgroupsPerDimension: 65535,
    maxComputeWorkgroupStorageSize: 16384,
    minStorageBufferOffsetAlignment: 256
  });

  const graphNodes = new Map<WalkaroundGraph, string[]>();
  const originalAdd = WalkaroundGraph.prototype.addComputePass;
  const add = vi.spyOn(WalkaroundGraph.prototype, 'addComputePass').mockImplementation(function (
    this: WalkaroundGraph,
    node
  ) {
    const nodes = graphNodes.get(this) ?? [];
    nodes.push(node.id);
    graphNodes.set(this, nodes);
    originalAdd.call(this, node);
  });
  const compile = vi.spyOn(WalkaroundGraph.prototype, 'compile').mockImplementation(function (
    this: WalkaroundGraph
  ) {
    return {stats: {nodeOrder: graphNodes.get(this) ?? []}, destroy() {}} as ReturnType<
      WalkaroundGraph['compile']
    >;
  });
  const reads = new Map<string, number>();
  const durations = new Map([
    ['replay-analytic-flow', 0.02],
    ['simulate-depth-scale-drift', 0.015],
    ['depth-tsdf-fusion-integrate', 8.48]
  ]);
  let finishFirstDepth = () => {};
  const submit = vi
    .spyOn(timing, 'submitGPUCommandGraphWithTimings')
    .mockImplementation((_device, graph, _parameters, flags) => {
      const sampledPass = graph.stats.nodeOrder.find(id => durations.has(id));
      return {
        timestamped: Boolean(flags?.timestamps),
        encoding: {} as timing.GPUCommandGraphTimedSubmission['encoding'],
        destroy() {},
        async readTimings() {
          if (!sampledPass) return undefined;
          const attempt = (reads.get(sampledPass) ?? 0) + 1;
          reads.set(sampledPass, attempt);
          if (sampledPass === 'simulate-depth-scale-drift' && attempt === 1) {
            await new Promise<void>(resolve => {
              finishFirstDepth = resolve;
            });
          }
          return {
            nodes: [],
            cpuEncodeTimeMilliseconds: 0,
            gpuTimeMilliseconds: durations.get(sampledPass)! * attempt
          };
        }
      };
    });
  let pipeline: WalkaroundPipeline | undefined;
  try {
    pipeline = new WalkaroundPipeline(device);
    pipeline.step(0);
    pipeline.setGoal(145);
    pipeline.step(18);
    expect(pipeline.step(20)).not.toContain('route');
    expect.soft(pipeline.step(21)).toContain('route');
    expect(pipeline.step(22)).not.toContain('route');
    pipeline.step(24);
    await Promise.resolve();
    const milliseconds = () =>
      new Map(pipeline!.stageReadings.map(stage => [stage.name, stage.gpuMs]));
    expect(milliseconds().get('flow')).toBe(0.02);
    expect(milliseconds().get('depth')).toBe(0.03);
    expect(milliseconds().get('fusion')).toBe(16.96);
    finishFirstDepth();
    await Promise.resolve();
    await Promise.resolve();
    expect(milliseconds().get('depth')).toBe(0.03);
  } finally {
    finishFirstDepth();
    pipeline?.destroy();
    submit.mockRestore();
    compile.mockRestore();
    add.mockRestore();
    device.destroy();
  }
});
