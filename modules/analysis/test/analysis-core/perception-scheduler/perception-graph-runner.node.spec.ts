// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphNodeTiming,
  type GPUCommandGraphTimingReport
} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  PerceptionGraphRunner,
  PerceptionScheduler,
  type PerceptionGraphStage,
  type PerceptionStageRun
} from '@luma-contributors/analysis/analysis-core';

import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const DEPTH_NODE: GPUCommandGraphNodeTiming = {
  id: 'depth-node',
  type: 'compute',
  cpuEncodeTimeMilliseconds: 0,
  hasGPUTimestamps: true,
  gpuTimeMilliseconds: 9
};
const FULL_TIMING = {gpuTimeMilliseconds: 9, cpuEncodeTimeMilliseconds: 0, nodes: [DEPTH_NODE]};

function makeRunner(
  timestamps: boolean,
  timingFailure?: Error,
  gpuTimeBudgetMilliseconds = 8,
  nodes: readonly GPUCommandGraphNodeTiming[] = [DEPTH_NODE]
) {
  let signalFence = () => {};
  const signaled = new Promise<void>(resolve => {
    signalFence = () => resolve();
  });
  const destroyQuery = vi.fn();
  const destroyFence = vi.fn();
  const destroyEncoder = vi.fn();
  const createFence = vi.fn(() => ({signaled, destroy: destroyFence}));
  const createQuerySet = vi.fn(() => ({destroy: destroyQuery}));
  const finish = vi.fn(() => ({}));
  const createCommandEncoder = vi.fn(() => ({finish, destroy: destroyEncoder}));
  const submit = vi.fn();
  const readTimings = vi.fn(async (): Promise<GPUCommandGraphTimingReport> => {
    if (timingFailure) throw timingFailure;
    return FULL_TIMING;
  });
  const device = {
    features: new Set(timestamps ? ['timestamp-query'] : []),
    createQuerySet,
    createCommandEncoder,
    createFence,
    submit
  } as unknown as Device;
  const compiled = {
    device,
    stats: {nodeOrder: nodes.map(node => node.id)},
    preflight: {conditionalNodeCount: nodes.filter(node => node.condition).length, nodes},
    encode: () => ({
      stats: {nodeCount: nodes.length, nodes},
      canReadGPUTimings: timestamps,
      readTimings
    })
  } as unknown as CompiledGPUCommandGraph;
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds,
    stages: [
      {
        id: 'depth',
        outputSlot: 'depth',
        targetRate: 'every-frame',
        resolutions: [
          {width: 2, height: 1, estimatedGPUTimeMilliseconds: 2},
          {width: 4, height: 1, estimatedGPUTimeMilliseconds: 6}
        ]
      }
    ]
  });
  const prepareStage = vi.fn(
    (_run: PerceptionStageRun): PerceptionGraphStage<void> => ({
      compiled,
      encodeOptions: {parameters: undefined}
    })
  );
  const runner = new PerceptionGraphRunner({device, scheduler, prepareStage});
  return {
    runner,
    scheduler,
    device,
    signalFence,
    createFence,
    createQuerySet,
    createCommandEncoder,
    finish,
    destroyEncoder,
    destroyQuery,
    destroyFence,
    submit,
    readTimings,
    prepareStage,
    compiled
  };
}

it('returns while GPU work is pending and applies timing evidence only to a later frame', async () => {
  const {runner, signalFence, destroyFence, destroyQuery, submit, readTimings, prepareStage} =
    makeRunner(true);
  const first = runner.runFrame({frameId: 10, timeMilliseconds: 0});
  expect(first.submissions[0].resolution.width).toBe(4);
  const busy = runner.runFrame({frameId: 11, timeMilliseconds: 16});
  expect(busy.status.get('depth')).toBe('queue-busy');
  expect(busy.outputs.get('depth')?.ageMilliseconds).toBe(16);
  expect(prepareStage).toHaveBeenCalledTimes(1);
  expect(submit).toHaveBeenCalledTimes(1);

  signalFence();
  const settled = await first.completion;
  expect(settled?.timings).toEqual([
    {
      stageId: 'depth',
      submittedFrameId: 10,
      clockEpoch: 0,
      resolutionIndex: 1,
      gpuTimeMilliseconds: 9,
      source: 'gpu'
    }
  ]);
  expect(destroyQuery).toHaveBeenCalledTimes(1);
  expect(destroyFence).toHaveBeenCalledTimes(1);
  expect(readTimings).toHaveBeenCalledTimes(1);

  const next = runner.runFrame({
    frameId: 12,
    timeMilliseconds: 32,
    timings: [{stageId: 'depth', submittedFrameId: 10, resolutionIndex: 1, gpuTimeMilliseconds: 4}]
  });
  expect(next.submissions[0].resolution.width).toBe(2);
  expect(next.timings).toHaveLength(2);
  await next.completion;
});

it.each([
  false,
  true
])('uses caller costs when timestamps are absent or fail (%s)', async timestamps => {
  const timingFailure = new Error('timestamp read failed');
  const {runner, signalFence, readTimings, destroyQuery} = makeRunner(timestamps, timingFailure);
  const first = runner.runFrame({frameId: 0, timeMilliseconds: 0});
  signalFence();
  const settled = await first.completion;
  expect(settled?.timings).toEqual([]);
  expect(settled?.timingErrors.get('depth')).toBe(timestamps ? timingFailure : undefined);
  expect(readTimings).toHaveBeenCalledTimes(timestamps ? 1 : 0);
  expect(destroyQuery).toHaveBeenCalledTimes(timestamps ? 1 : 0);
  const fallback = runner.runFrame({
    frameId: 1,
    timeMilliseconds: 16,
    timings: [{stageId: 'depth', submittedFrameId: 0, resolutionIndex: 1, gpuTimeMilliseconds: 10}]
  });
  expect(fallback.submissions[0].resolution.width).toBe(2);
  await fallback.completion;
});

it('rejects graph preparation on another device or a missing preparation callback', () => {
  const {runner, device, scheduler, submit, prepareStage} = makeRunner(false);
  expect(
    () => new PerceptionGraphRunner({device, scheduler, prepareStage: undefined as never})
  ).toThrow('perception-scheduler prepareStage must be a function');
  prepareStage.mockReturnValueOnce({
    compiled: {device: {}} as CompiledGPUCommandGraph,
    encodeOptions: {parameters: undefined}
  });
  const result = runner.runFrame({frameId: 0, timeMilliseconds: 0});
  expect(result.errors.get('depth')).toMatchObject({
    message: 'perception-scheduler prepareStage must return a compiled graph on the runner device'
  });
  expect(result.outputs.size).toBe(0);
  expect(submit).not.toHaveBeenCalled();
});

it('stops adding queue work if a submitted batch cannot be fenced', async () => {
  const {runner, createFence, submit} = makeRunner(false);
  const failure = new Error('fence allocation failed');
  createFence.mockImplementationOnce(() => {
    throw failure;
  });
  const result = runner.runFrame({frameId: 0, timeMilliseconds: 0});
  expect(result.submissions).toHaveLength(1);
  expect((await result.completion)?.queueError).toBe(failure);
  const next = runner.runFrame({frameId: 1, timeMilliseconds: 16});
  expect(next.status.get('depth')).toBe('queue-busy');
  expect(submit).toHaveBeenCalledTimes(1);
});

it('withholds cached metadata after submission may have overwritten the slot', async () => {
  const {runner, signalFence, destroyEncoder, submit} = makeRunner(false);
  const first = runner.runFrame({frameId: 0, timeMilliseconds: 0});
  signalFence();
  await first.completion;
  expect(first.outputs.get('depth')?.sourceFrameId).toBe(0);

  const failure = new Error('cleanup after enqueue failed');
  destroyEncoder.mockImplementationOnce(() => {
    throw failure;
  });
  const second = runner.runFrame({frameId: 1, timeMilliseconds: 16});
  expect(submit).toHaveBeenCalledTimes(2);
  expect(second.errors.get('depth')).toBe(failure);
  expect(second.outputs.has('depth')).toBe(false);
  expect(second.status.get('depth')).toBe('failed');
  await second.completion;
});

it.each([
  'createQuerySet',
  'createCommandEncoder',
  'finish'
] as const)('preserves the cached output when %s fails before enqueue', async failurePoint => {
  const fixture = makeRunner(true);
  const {runner, signalFence, submit} = fixture;
  const first = runner.runFrame({frameId: 10, timeMilliseconds: 0});
  signalFence();
  await first.completion;

  const failure = new Error('pre-enqueue failure');
  fixture[failurePoint].mockImplementationOnce(() => {
    throw failure;
  });
  const next = runner.runFrame({frameId: 11, timeMilliseconds: 16});
  expect(next.errors.get('depth')).toBe(failure);
  expect(next.outputs.get('depth')).toMatchObject({sourceFrameId: 10, ageMilliseconds: 16});
  expect(next.estimatedGPUTimeMilliseconds).toBe(0);
  expect(next.queueCompletion).toBeUndefined();
  expect(submit).toHaveBeenCalledTimes(1);
});

it('prefers full caller cost to a partial timestamp report from a graph with a copy', async () => {
  const compute = {...DEPTH_NODE, gpuTimeMilliseconds: 1};
  const copy: GPUCommandGraphNodeTiming = {
    id: 'copy-output',
    type: 'copy',
    cpuEncodeTimeMilliseconds: 0,
    hasGPUTimestamps: false
  };
  const nodes = [compute, copy];
  const {runner, signalFence, readTimings, submit} = makeRunner(true, undefined, 4, nodes);
  readTimings.mockResolvedValueOnce({
    gpuTimeMilliseconds: 1,
    cpuEncodeTimeMilliseconds: 0,
    nodes
  });
  const first = runner.runFrame({frameId: 10, timeMilliseconds: 0});
  expect(first.submissions[0].resolutionIndex).toBe(0);
  signalFence();
  expect((await first.completion)?.timings).toEqual([]);

  const next = runner.runFrame({
    frameId: 11,
    timeMilliseconds: 16,
    timings: [{stageId: 'depth', submittedFrameId: 10, resolutionIndex: 0, gpuTimeMilliseconds: 10}]
  });
  expect(next.status.get('depth')).toBe('budget');
  expect(submit).toHaveBeenCalledTimes(1);
});

it('requires an encoding-visible writer declaration for a conditional multi-node graph', () => {
  const {runner, prepareStage, compiled, submit} = makeRunner(false, undefined, 8, [
    {...DEPTH_NODE, condition: {id: 'gate', source: 'gpu', outcome: 'gpu-resolved'}},
    {...DEPTH_NODE, id: 'another-node'}
  ]);
  const cases = [
    [undefined, 'must identify the writer for a conditional multi-node graph'],
    ['missing', 'must name a node in the compiled graph'],
    [DEPTH_NODE.id, 'must name a writer whose execution is known at encode time']
  ] as const;
  for (const [frameId, [outputNodeId, message]] of cases.entries()) {
    prepareStage.mockReturnValueOnce({
      compiled,
      outputNodeId,
      encodeOptions: {parameters: undefined}
    });
    const result = runner.runFrame({frameId, timeMilliseconds: frameId});
    expect(result.errors.get('depth')).toMatchObject({
      message: `perception-scheduler prepareStage.outputNodeId ${message}`
    });
    expect(result.outputs.size).toBe(0);
  }
  expect(submit).not.toHaveBeenCalled();
});

it('admits another fenced batch while the earlier timestamp read stays outstanding', async () => {
  const {runner, signalFence, readTimings, createQuerySet, submit} = makeRunner(true);
  let finishTiming = () => {};
  readTimings.mockReturnValueOnce(
    new Promise(resolve => {
      finishTiming = () => resolve(FULL_TIMING);
    })
  );
  const first = runner.runFrame({frameId: 10, timeMilliseconds: 0});
  signalFence();
  expect(await first.queueCompletion).toEqual({});

  try {
    const second = runner.runFrame({frameId: 11, timeMilliseconds: 16});
    expect(second.status.get('depth')).toBe('submitted');
    expect(submit).toHaveBeenCalledTimes(2);
    expect(createQuerySet).toHaveBeenCalledTimes(1);
    expect(readTimings).toHaveBeenCalledTimes(1);
    expect((await second.completion)?.timings).toEqual([]);
  } finally {
    finishTiming();
    await first.completion;
  }
  const third = runner.runFrame({frameId: 12, timeMilliseconds: 32});
  expect(third.submissions[0].resolutionIndex).toBe(0);
  expect(createQuerySet).toHaveBeenCalledTimes(2);
  await third.completion;
});

it('keeps delayed GPU timing from the old clock epoch out of the new schedule', async () => {
  const {runner, signalFence, readTimings} = makeRunner(true);
  let finishTiming = () => {};
  readTimings.mockReturnValueOnce(
    new Promise(resolve => {
      finishTiming = () => resolve(FULL_TIMING);
    })
  );
  const first = runner.runFrame({frameId: 10, timestampMicroseconds: 1_000_000});
  signalFence();
  await first.queueCompletion;

  try {
    const seek = runner.runFrame({frameId: 11, timestampMicroseconds: 0});
    expect(seek.clockStatus).toBe('reset');
    expect(seek.submissions[0]).toMatchObject({clockEpoch: 1, resolutionIndex: 1});
    await seek.queueCompletion;
  } finally {
    finishTiming();
    await first.completion;
  }

  const next = runner.runFrame({frameId: 12, timestampMicroseconds: 16_000});
  expect(next.timings).toEqual([]);
  expect(next.submissions[0].resolutionIndex).toBe(1);
  await next.completion;
});

it('rejects an indirect publisher before a zero-work dispatch can claim a cached slot', async () => {
  const fixture = makeRunner(false);
  const {runner, compiled, prepareStage, signalFence, submit} = fixture;
  const first = runner.runFrame({frameId: 0, timestampMicroseconds: 0});
  signalFence();
  await first.completion;
  const unknownWriter = {
    ...compiled,
    preflight: {
      ...compiled.preflight,
      nodes: [
        {
          ...compiled.preflight.nodes[0],
          resources: [{id: 'dispatch-record', kind: 'buffer', usage: 'indirect'}]
        }
      ]
    }
  } as unknown as CompiledGPUCommandGraph;
  prepareStage.mockReturnValueOnce({
    compiled: unknownWriter,
    encodeOptions: {parameters: undefined}
  });
  const second = runner.runFrame({frameId: 1, timestampMicroseconds: 16_000});
  expect(second.status.get('depth')).toBe('failed');
  expect(second.errors.get('depth')).toMatchObject({
    message:
      'perception-scheduler prepareStage.outputNodeId must name a writer whose execution is known at encode time'
  });
  expect(second.outputs.get('depth')).toMatchObject({
    submittedFrameId: 0,
    ageFrames: 1
  });
  expect(submit).toHaveBeenCalledTimes(1);
});

it('invalidates a cached slot when a reported preparation write precedes a binding failure', async () => {
  const {device, compiled, signalFence, submit} = makeRunner(false);
  const resolutions = [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}];
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: 2,
    stages: [
      {
        id: 'writer',
        outputSlot: 'slot',
        targetRate: 'every-frame',
        resolutions
      },
      {
        id: 'consumer',
        outputSlot: 'consumer',
        targetRate: 'every-frame',
        resolutions,
        dependencies: [{stageId: 'writer', freshness: 'cached'}],
        sourceFrameDependency: 'writer'
      }
    ]
  });
  let residentWord = 7;
  const queuedWrite = vi.fn((value: number) => {
    residentWord = value;
  });
  const readCached = vi.fn();
  const bindingFailure = new Error('binding failed after queue.writeBuffer');
  const runner = new PerceptionGraphRunner({
    device,
    scheduler,
    timestamps: false,
    prepareStage(run, reportOutputWrite?: () => void) {
      if (run.stageId === 'consumer') {
        readCached(run.sourceFrameId, residentWord);
        return undefined;
      }
      if (run.submittedFrameId === 1) {
        reportOutputWrite?.();
        queuedWrite(99);
        throw bindingFailure;
      }
      return {compiled, encodeOptions: {parameters: undefined}};
    }
  });
  const first = runner.runFrame({frameId: 0, timestampMicroseconds: 0});
  signalFence();
  await first.completion;
  expect(readCached.mock.calls).toEqual([[0, 7]]);
  const second = runner.runFrame({frameId: 1, timestampMicroseconds: 16_000});
  expect(queuedWrite.mock.calls).toEqual([[99]]);
  expect(second.status.get('writer')).toBe('failed');
  expect(second.errors.get('writer')).toBe(bindingFailure);
  expect(second.outputs.has('slot')).toBe(false);
  expect(second.status.get('consumer')).toBe('dependency-unavailable');
  expect(readCached.mock.calls).toEqual([[0, 7]]);
  expect(submit).toHaveBeenCalledTimes(1);
  expect(second.estimatedGPUTimeMilliseconds).toBe(1);
  expect(await second.queueCompletion).toEqual({});
});

it('does not accept the encode statistics of a real zero-command fill as a publication', async () => {
  const device = createNullWebGPUDevice();
  const submit = vi.spyOn(device, 'submit').mockImplementation(() => {});
  vi.spyOn(device, 'createCommandEncoder').mockImplementation(
    () =>
      ({
        device,
        finish: () => ({}),
        destroy() {},
        pushDebugGroup() {},
        popDebugGroup() {},
        getTimeProfilingQuerySet: () => undefined,
        beginComputePass: () => ({props: {}, end() {}, pushDebugGroup() {}, popDebugGroup() {}})
      }) as unknown as ReturnType<Device['createCommandEncoder']>
  );
  vi.spyOn(device, 'createFence').mockImplementation(
    () => ({signaled: Promise.resolve(), destroy() {}}) as ReturnType<Device['createFence']>
  );
  const graph = new GPUCommandGraph(device);
  graph.add(
    createFillNode(graph, {
      id: 'empty-fill',
      operation: 'PerceptionReplayFixture',
      view: createTransientView(graph, 'empty-target', 'uint32', 0),
      componentCount: 0,
      type: 'u32',
      value: '99u'
    })
  );
  const compiled = graph.compile();
  try {
    expect(compiled.preflight.nodes[0]).toMatchObject({commandCount: 0, writeByteLength: 0});
    const scheduler = new PerceptionScheduler({
      gpuTimeBudgetMilliseconds: 1,
      stages: [
        {
          id: 'writer',
          outputSlot: 'writer',
          targetRate: 'every-frame',
          resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
        }
      ]
    });
    const runner = new PerceptionGraphRunner({
      device,
      scheduler,
      timestamps: false,
      prepareStage: () => ({compiled, encodeOptions: {parameters: undefined}})
    });
    const frame = runner.runFrame({frameId: 0, timestampMicroseconds: 0});
    expect([...frame.errors.values()]).toEqual([]);
    expect(frame.status.get('writer')).toBe('skipped');
    expect(frame.outputs.size).toBe(0);
    expect(frame.estimatedGPUTimeMilliseconds).toBe(0);
    expect(submit).not.toHaveBeenCalled();
  } finally {
    compiled.destroy();
    device.destroy();
  }
});

it('publishes an unestimated copy and preserves it across an empty fill', async () => {
  const device = createNullWebGPUDevice();
  const source = device.createBuffer({
    usage: Buffer.COPY_SRC,
    data: Uint32Array.of(41, 42, 43, 44)
  });
  const destination = device.createBuffer({
    usage: Buffer.COPY_DST,
    data: Uint32Array.of(7, 7, 7, 7)
  });
  const submit = vi.spyOn(device, 'submit');
  vi.spyOn(device, 'createFence').mockImplementation(
    () => ({signaled: Promise.resolve(), destroy() {}}) as ReturnType<Device['createFence']>
  );
  const graph = new GPUCommandGraph(device);
  graph.add({
    id: 'copy-frame',
    type: 'copy',
    workload: {operation: 'FrameCopy'},
    compile: () => ({
      encode: ({commandEncoder}) =>
        commandEncoder.copyBufferToBuffer({
          sourceBuffer: source,
          destinationBuffer: destination,
          size: 16
        })
    })
  });
  const emptyGraph = new GPUCommandGraph(device, {id: 'empty-fill-control'});
  emptyGraph.add(
    createFillNode(emptyGraph, {
      id: 'empty-fill',
      operation: 'PerceptionReplayFixture',
      view: importGraphBuffer(emptyGraph, 'destination', destination, 'uint32', 4),
      componentCount: 0,
      type: 'u32',
      value: '99u'
    })
  );
  const copied = graph.compile();
  const empty = emptyGraph.compile();
  const readDestination = async () => {
    const bytes = await destination.readAsync();
    return [...new Uint32Array(bytes.buffer, bytes.byteOffset, 4)];
  };
  try {
    expect(copied.preflight.nodes[0]).toMatchObject({
      operation: 'FrameCopy',
      commandCount: 0,
      resources: []
    });
    const scheduler = new PerceptionScheduler({
      gpuTimeBudgetMilliseconds: 1,
      stages: [
        {
          id: 'writer',
          outputSlot: 'writer',
          targetRate: 'every-frame',
          resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
        }
      ]
    });
    const runner = new PerceptionGraphRunner({
      device,
      scheduler,
      timestamps: false,
      prepareStage: run => ({
        compiled: run.submittedFrameId === 5 ? copied : empty,
        encodeOptions: {parameters: undefined}
      })
    });
    const frame = runner.runFrame({frameId: 5, timestampMicroseconds: 0});
    expect(await readDestination()).toEqual([41, 42, 43, 44]);
    expect(submit).toHaveBeenCalledTimes(1);
    expect([...frame.errors.values()]).toEqual([]);
    expect(frame.status.get('writer')).toBe('submitted');
    expect(frame.outputs.get('writer')).toMatchObject({submittedFrameId: 5, ageFrames: 0});
    expect(frame.estimatedGPUTimeMilliseconds).toBe(1);
    expect(await frame.queueCompletion).toEqual({});

    const skipped = runner.runFrame({frameId: 6, timestampMicroseconds: 16_000});
    expect(await readDestination()).toEqual([41, 42, 43, 44]);
    expect(submit).toHaveBeenCalledTimes(1);
    expect([...skipped.errors.values()]).toEqual([]);
    expect(skipped.status.get('writer')).toBe('skipped');
    expect(skipped.outputs.get('writer')).toMatchObject({submittedFrameId: 5, ageFrames: 1});
    expect(skipped.estimatedGPUTimeMilliseconds).toBe(0);
  } finally {
    empty.destroy();
    copied.destroy();
    destination.destroy();
    source.destroy();
    device.destroy();
  }
});
