// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {PerceptionWeightCache} from '../shared/weights/index';
import {LiveRig, loadLiveWeights} from './src/live';
import {depthAgeFrames, depthUpdates, liveDepthDue, LiveFramePacing} from './src/live-publication';
import {makeSynchronizer} from './src/synchronization';

it('drops busy ticks before enqueueing uploads, inference or display', async () => {
  let signal!: () => void;
  const signaled = new Promise<void>(resolve => {
    signal = resolve;
  });
  const actions: string[] = [];
  const device = new NullDevice({});
  const createFence = vi.fn(() => {
    actions.push('fence');
    const fence = device.createFence();
    Object.defineProperty(fence, 'signaled', {value: signaled});
    vi.spyOn(fence, 'destroy');
    return fence;
  });
  const pacer = new LiveFramePacing({createFence});
  const first = pacer.submit(() => {
    actions.push('upload', 'batch', 'depth', 'draw');
    return 'first';
  });
  expect(createFence).toHaveBeenCalledTimes(1);
  const superseded = vi.fn(() => 'superseded');
  expect(pacer.submit(superseded)).toBeUndefined();
  expect(superseded).not.toHaveBeenCalled();
  expect(actions).toEqual(['upload', 'batch', 'depth', 'draw', 'fence']);
  signal();
  await expect(first).resolves.toBe('first');
  expect(createFence.mock.results[0].value.destroy).toHaveBeenCalledTimes(1);
  await expect(pacer.submit(() => 'latest')).resolves.toBe('latest');
  expect(createFence).toHaveBeenCalledTimes(2);
});

it('keeps per-camera source ages while RGB advances or repeats a frame', () => {
  const synchronizer = makeSynchronizer(40, true);
  const select = (
    north: number,
    east: number,
    northId: number,
    eastId: number,
    reference: number
  ) =>
    synchronizer.synchronize(
      reference,
      new Map([
        ['North', [{timestampMicroseconds: north, frameIndex: northId, source: 'north'}]],
        ['East', [{timestampMicroseconds: east, frameIndex: eastId, source: 'east'}]]
      ])
    );
  const first = select(900_000, 915_000, 12, 16, 920_000);
  const enabled = Uint32Array.of(1, 1, 0, 0);
  const published = depthUpdates(first, enabled, []);
  const [north, east] = published;
  expect(north).toMatchObject({frameIndex: 12, timestampMicroseconds: 900_000});
  expect(east).toMatchObject({frameIndex: 16, timestampMicroseconds: 915_000});
  expect(depthAgeFrames(north!, 16)).toBe(4);
  expect(depthAgeFrames(east!, 17)).toBe(1);
  const repeated = synchronizer.synchronize(
    930_000,
    new Map([['North', [{timestampMicroseconds: 900_000, frameIndex: 12, source: 'north'}]]]),
    first
  );
  expect(repeated.cameras[0].status).toBe('stale');
  expect(depthUpdates(repeated, enabled, published)).toEqual([
    undefined,
    undefined,
    undefined,
    undefined
  ]);
  const updated = depthUpdates(select(960_000, 915_000, 13, 16, 950_000), enabled, published);
  expect(updated[0]).toMatchObject({frameIndex: 13, timestampMicroseconds: 960_000});
  expect(updated[1]).toBeUndefined();
  expect(depthAgeFrames(east!, 20)).toBe(4);
});

it('refuses oversized checkpoint bodies and unsupported shards before entering the weight cache', async () => {
  const load = vi.spyOn(PerceptionWeightCache.prototype, 'load');
  try {
    const source = {
      url: 'https://example.org/weights',
      bytes: 256 * 1024 * 1024 + 1,
      sha256: '0'.repeat(64)
    };
    const signal = new AbortController().signal;
    const limits = {
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 256 * 1024 * 1024
    };
    await expect(loadLiveWeights(source, limits, signal, () => {})).rejects.toThrow(
      /weights.bytes/
    );
    await expect(
      loadLiveWeights({...source, bytes: 16}, {...limits, maxBufferSize: 4}, signal, () => {})
    ).rejects.toThrow(/maxBufferSize/);
    await expect(
      loadLiveWeights(
        {...source, bytes: 16},
        {...limits, maxStorageBufferBindingSize: 4},
        signal,
        () => {}
      )
    ).rejects.toThrow(/maxStorageBufferBindingSize/);
    expect(load).not.toHaveBeenCalled();
  } finally {
    load.mockRestore();
  }
});

it('requests live depth one second after the last accepted depth submission', () => {
  expect(liveDepthDue(25, undefined)).toBe(true);
  expect(liveDepthDue(1024, 25)).toBe(false);
  expect(liveDepthDue(1025, 25)).toBe(true);
  // A skipped request keeps the original clock and remains due.
  expect(liveDepthDue(1066, 25)).toBe(true);
  expect(liveDepthDue(1067, 1066)).toBe(false);
});

it('orders real uploads, batch, accepted depth submissions and draw, and publishes only accepted RGB', async () => {
  const now = 1000;
  const sourceTime = 983333;
  const sourceIds = ['North', 'East', 'South', 'West'];
  const actions: string[] = [];
  const nullDevice = new NullDevice({});
  const acceptance = vi.fn((_value: Uint32Array) => actions.push('acceptance'));
  const stamps = vi.fn((_value: Uint32Array) => actions.push('stamps'));
  const device = {
    createCommandEncoder: () => ({finish: () => ({}), destroy: () => {}}),
    submit: () => actions.push('submit'),
    createFence: () => {
      actions.push('fence');
      return nullDevice.createFence();
    }
  };
  // Use the actual LiveRig enqueue and pacing methods while substituting the device boundary.
  const rig: LiveRig = Object.assign(Object.create(LiveRig.prototype), {
    device,
    pacing: new LiveFramePacing(device),
    sourceKind: 'device',
    cameraRig: makeSynchronizer(40, true),
    captures: sourceIds.map((_, index) => ({
      frames: [
        {
          frameIndex: index + 3,
          timestampMicroseconds: sourceTime,
          source: {displayWidth: index === 0 ? 1280 : 640, displayHeight: index === 0 ? 720 : 480}
        }
      ]
    })),
    textures: sourceIds.map(id => ({
      width: 640,
      height: 480,
      copyExternalImage: () => actions.push('upload ' + id)
    })),
    batchParameters: {buffer: {write: acceptance}},
    captureStamps: {buffer: {write: stamps}},
    scheduler: {
      runFrame: (_frame: unknown, submit: (stage: {stageId: string}) => boolean) => {
        expect(submit({stageId: 'batch'})).toBe(true);
        expect(submit({stageId: 'depth'})).toBe(true);
        return {errors: new Map()};
      }
    },
    batchGraph: {encode: () => actions.push('batch')},
    depthGraphs: sourceIds.map(id => ({encode: () => actions.push('depth ' + id)})),
    depthSources: [],
    currentFrame: 0
  });
  const published = await rig.step(now, false, () => actions.push('draw'));
  expect(acceptance).toHaveBeenCalledWith(Uint32Array.of(0, 1, 1, 1));
  expect(actions).toEqual([
    'upload East',
    'upload South',
    'upload West',
    'acceptance',
    'stamps',
    'batch',
    'submit',
    'depth East',
    'submit',
    'depth South',
    'submit',
    'depth West',
    'submit',
    'draw',
    'fence'
  ]);
  expect(published?.selection.cameras.map(entry => (entry.status === 'fresh' ? 1 : 0))).toEqual([
    ...acceptance.mock.calls[0][0]
  ]);
  expect(published?.depthSources.map(source => source?.frameIndex)).toEqual([undefined, 4, 5, 6]);
  expect(stamps.mock.calls[0][0].filter((_, index) => index % 4 === 0)).toEqual(
    Uint32Array.of(0xffffffff, 4, 5, 6)
  );
  nullDevice.destroy();
});

it('rejects empty, over-capacity and mixed-source live rigs before requesting media', async () => {
  const device = new NullDevice({});
  const signal = new AbortController().signal;
  const sources = Array.from({length: 5}, (_, index) => ({
    kind: 'device' as const,
    id: String(index)
  }));
  try {
    for (const count of [0, 1, 3, 5]) {
      await expect(
        LiveRig.open(device, sources.slice(0, count), undefined, signal)
      ).rejects.toThrow('Choose four video sources');
    }
    await expect(
      LiveRig.open(
        device,
        [...sources.slice(0, 3), {kind: 'file', file: new File([], 'local.mp4')}],
        undefined,
        signal
      )
    ).rejects.toThrow('Choose one source type per camera rig');
  } finally {
    device.destroy();
  }
});
