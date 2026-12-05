// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  PerceptionGraphRunner,
  PerceptionScheduler,
  type PerceptionGraphCompletion
} from '../../../src/analysis-core/perception-scheduler/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  REPLAY_FRAMES,
  REPLAY_ORACLE,
  REPLAY_ORDER,
  REPLAY_SCHEDULER
} from './perception-replay-oracle';

function compileStage(
  device: Device,
  id: string,
  input: Buffer,
  output: Buffer,
  digit: number,
  shouldWrite?: () => boolean,
  auxiliary?: Buffer
) {
  const graph = new GPUCommandGraph(device, {id});
  const source = importGraphBuffer(graph, 'source', input, 'uint32', 1);
  const destination = importGraphBuffer(graph, 'destination', output, 'uint32', 1);
  if (auxiliary) {
    const scratch = importGraphBuffer(graph, 'scratch', auxiliary, 'uint32', 1);
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-auxiliary`,
        operation: 'PerceptionReplayFixture',
        invocationCount: 1,
        bindings: [{name: 'auxiliaryWord', view: scratch, type: 'u32', access: 'read_write'}],
        body: 'auxiliaryWord[auxiliaryWordOffset] = auxiliaryWord[auxiliaryWordOffset] + 1u;'
      })
    );
  }
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${id}-write`,
      operation: 'PerceptionReplayFixture',
      invocationCount: 1,
      condition: shouldWrite
        ? {id: `${id}-ready`, source: 'cpu', evaluate: shouldWrite}
        : undefined,
      bindings: [
        {name: 'sourceWord', view: source, type: 'u32', access: 'read'},
        {name: 'resultWord', view: destination, type: 'u32', access: 'read_write'}
      ],
      body: `resultWord[resultWordOffset] = 10u * sourceWord[sourceWordOffset] + ${digit}u;`
    })
  );
  return graph.compile();
}

it('replays fixed GPU stages against the CPU clock and resident-value oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scheduler = new PerceptionScheduler(REPLAY_SCHEDULER);
  const buffers: Buffer[] = [];
  const compiled = new Map<string, CompiledGPUCommandGraph>();
  let completion: Promise<PerceptionGraphCompletion> | undefined;
  try {
    const clock = createInputBuffer(device, new Uint32Array([0]));
    buffers.push(clock);
    const outputs = new Map<string, Buffer>();
    for (const stageId of REPLAY_ORDER) {
      const output = createOutputBuffer(device, 1);
      buffers.push(output);
      outputs.set(stageId, output);
    }
    compiled.set('flow/1', compileStage(device, 'flow', clock, outputs.get('flow')!, 1));
    compiled.set(
      'depth/2',
      compileStage(device, 'depth-small', outputs.get('flow')!, outputs.get('depth')!, 2)
    );
    compiled.set(
      'depth/4',
      compileStage(device, 'depth-large', outputs.get('flow')!, outputs.get('depth')!, 4)
    );
    compiled.set(
      'mask/1',
      compileStage(device, 'mask', outputs.get('depth')!, outputs.get('mask')!, 3)
    );
    compiled.set(
      'language/1',
      compileStage(device, 'language', outputs.get('depth')!, outputs.get('language')!, 9)
    );
    const runner = new PerceptionGraphRunner({
      device,
      scheduler,
      timestamps: false,
      prepareStage: run => ({
        compiled: compiled.get(`${run.stageId}/${run.resolution.width}`)!,
        encodeOptions: {parameters: undefined}
      })
    });

    for (const [frameIndex, frame] of REPLAY_FRAMES.entries()) {
      clock.write(new Uint32Array([frame.frameId]));
      const result = runner.runFrame(frame);
      completion = result.completion;
      const expected = REPLAY_ORACLE[frameIndex];
      expect(result.submissions.map(run => run.stageId)).toEqual(expected.submissions);
      expect(
        REPLAY_ORDER.map(stageId => result.outputs.get(`${stageId}-output`)?.sourceFrameId)
      ).toEqual(expected.sourceFrames);
      expect(result.errors.size).toBe(0);
      if (expected.submissions.length > 0) {
        expect(result.queueCompletion).toBeDefined();
        expect(completion).toBeDefined();
        expect(await result.queueCompletion).toEqual({});
        const settled = await completion;
        expect(settled?.queueError).toBeUndefined();
        expect(settled?.timingErrors.size).toBe(0);
        expect(settled?.timings).toEqual([]);
      }
      const values: number[] = [];
      for (const stageId of REPLAY_ORDER) {
        const [value] = await readUint32(outputs.get(stageId)!, 1);
        values.push(value);
      }
      expect(values).toEqual(expected.values);
    }
  } finally {
    await completion;
    for (const graph of compiled.values()) graph.destroy();
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
});

it.each([
  false,
  true
])('keeps the resident output and its source when a writer is skipped (auxiliary work: %s)', async withAuxiliary => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const clock = createInputBuffer(device, new Uint32Array([10]));
  const depth = createOutputBuffer(device, 1);
  const consumer = createOutputBuffer(device, 1);
  const auxiliary = withAuxiliary ? createOutputBuffer(device, 1) : undefined;
  const graphs: CompiledGPUCommandGraph[] = [];
  let completion: Promise<PerceptionGraphCompletion> | undefined;
  let shouldWrite = true;
  try {
    const producerGraph = compileStage(
      device,
      'depth',
      clock,
      depth,
      1,
      () => shouldWrite,
      auxiliary
    );
    graphs.push(producerGraph);
    const consumerGraph = compileStage(device, 'consumer', depth, consumer, 3);
    graphs.push(consumerGraph);
    const resolutions = [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}];
    const scheduler = new PerceptionScheduler({
      gpuTimeBudgetMilliseconds: 2,
      stages: [
        {id: 'depth', outputSlot: 'depth', targetRate: 'every-frame', resolutions},
        {
          id: 'consumer',
          outputSlot: 'consumer',
          targetRate: 'on-demand',
          resolutions,
          dependencies: [{stageId: 'depth', freshness: 'current-frame'}]
        }
      ]
    });
    const runner = new PerceptionGraphRunner({
      device,
      scheduler,
      timestamps: false,
      prepareStage: run => ({
        compiled: run.stageId === 'depth' ? producerGraph : consumerGraph,
        outputNodeId: withAuxiliary && run.stageId === 'depth' ? 'depth-write' : undefined,
        encodeOptions: {parameters: undefined}
      })
    });
    const first = runner.runFrame({frameId: 10, timeMilliseconds: 0});
    completion = first.completion;
    expect(first.submissions.map(run => run.stageId)).toEqual(['depth']);
    expect(completion).toBeDefined();
    expect((await completion)?.queueError).toBeUndefined();
    expect(await readUint32(depth)).toEqual([101]);

    shouldWrite = false;
    clock.write(new Uint32Array([11]));
    const second = runner.runFrame({
      frameId: 11,
      timeMilliseconds: 16,
      requestedStageIds: ['consumer']
    });
    completion = second.completion;
    expect(second.submissions).toEqual([]);
    expect(second.estimatedGPUTimeMilliseconds).toBe(withAuxiliary ? 1 : 0);
    expect(second.status.get('depth')).toBe('skipped');
    expect(second.status.get('consumer')).toBe('dependency-unavailable');
    expect(second.outputs.get('depth')).toMatchObject({sourceFrameId: 10, ageMilliseconds: 16});
    expect(completion).toBeDefined();
    expect((await completion)?.queueError).toBeUndefined();
    expect(await readUint32(depth)).toEqual([101]);
    expect(await readUint32(consumer)).toEqual([0]);
    if (auxiliary) expect(await readUint32(auxiliary)).toEqual([2]);
  } finally {
    await completion;
    for (const graph of graphs) graph.destroy();
    auxiliary?.destroy();
    consumer.destroy();
    depth.destroy();
    clock.destroy();
  }
});
