// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {ImageGeometryWeightLayout} from '@luma-contributors/analysis/raster-analysis';
import {afterEach, beforeEach, expect, it, vi} from 'vitest';
import {loadWeights} from '../walkaround/src/weights';
import {LiveRig, loadLiveWeights} from './src/live';
import {openLiveRig} from './src/live-start';

const CHECKPOINT_URL = 'https://example.test/moge-fixture.safetensors';
// Bias at byte 0 and matrix at byte 256. The allocation is 264 bytes and the largest binding is 8.
const LAYOUT: ImageGeometryWeightLayout = {
  bufferLengths: [66],
  tensors: {
    bias: {buffer: 0, offset: 0, shape: [1]},
    matrix: {buffer: 0, offset: 64, shape: [2]}
  }
};
const LIMITS = {maxBufferSize: 264, maxStorageBufferBindingSize: 8};
const EXPECTED_SHARDS = [[1.5, ...Array<number>(63).fill(0), 2, -3]];
const fetchCheckpoint = vi.fn<typeof fetch>();
const entries = new Map<string, Map<string, ArrayBuffer>>();
const persist = vi.fn(
  async (versionEntries: Map<string, ArrayBuffer>, key: string, response: Response) => {
    versionEntries.set(key, await response.arrayBuffer());
  }
);

function makeCheckpoint(matrixDtype = 'F16'): ArrayBuffer {
  // Safetensors wire format. The payload encodes F16 [2, -3] followed by BF16 [1.5].
  const header = new TextEncoder().encode(
    JSON.stringify({
      matrix: {dtype: matrixDtype, shape: [2], data_offsets: [0, 4]},
      bias: {dtype: 'BF16', shape: [1], data_offsets: [4, 6]}
    })
  );
  const bytes = new ArrayBuffer(8 + header.length + 6);
  new DataView(bytes).setBigUint64(0, BigInt(header.length), true);
  new Uint8Array(bytes, 8).set(header);
  new Uint8Array(bytes, 8 + header.length).set([0x00, 0x40, 0x00, 0xc2, 0xc0, 0x3f]);
  return bytes;
}

async function checkpointSource(bytes: ArrayBuffer) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  const sha256 = Array.from(new Uint8Array(digest), value =>
    value.toString(16).padStart(2, '0')
  ).join('');
  return {url: CHECKPOINT_URL, sha256, bytes: bytes.byteLength};
}

beforeEach(() => {
  entries.clear();
  persist.mockClear();
  fetchCheckpoint.mockReset();
  fetchCheckpoint.mockRejectedValue(new Error('unexpected checkpoint request'));
  vi.stubGlobal('fetch', fetchCheckpoint);
  vi.stubGlobal('navigator', undefined);
  vi.stubGlobal('caches', {
    match: async (key: string, {cacheName}: {cacheName: string}) => {
      const bytes = entries.get(cacheName)?.get(key);
      return bytes ? new Response(bytes) : undefined;
    },
    open: async (cacheName: string) => {
      const versionEntries = entries.get(cacheName) ?? new Map<string, ArrayBuffer>();
      entries.set(cacheName, versionEntries);
      return {put: (key: string, response: Response) => persist(versionEntries, key, response)};
    }
  });
});

afterEach(() => vi.unstubAllGlobals());

it('loads a Walkaround checkpoint once and reuses its verified bytes in a new Camera rig session', async () => {
  const bytes = makeCheckpoint();
  const source = await checkpointSource(bytes);
  const changed = bytes.slice(0);
  // Replace 2 with 4 in the first tensor and leave tensor names, shapes and file length intact.
  new Uint8Array(changed)[changed.byteLength - 5] = 0x44;
  fetchCheckpoint.mockResolvedValueOnce(new Response(changed));

  await expect(
    loadWeights(source, LIMITS, new AbortController().signal, () => {}, LAYOUT)
  ).rejects.toThrow(/response SHA-256 does not match/);
  expect(persist).not.toHaveBeenCalled();

  fetchCheckpoint.mockResolvedValueOnce(new Response(bytes));
  const cold = await loadWeights(source, LIMITS, new AbortController().signal, () => {}, LAYOUT);
  expect(cold.shards.map(shard => Array.from(shard))).toEqual(EXPECTED_SHARDS);
  cold.shards[0][64] = 99;
  expect(persist).toHaveBeenCalledOnce();

  const warm = await loadLiveWeights(
    source,
    LIMITS,
    new AbortController().signal,
    () => {},
    LAYOUT
  );
  expect(warm.shards.map(shard => Array.from(shard))).toEqual(EXPECTED_SHARDS);
  expect(fetchCheckpoint).toHaveBeenCalledTimes(2);
});

it('checks the physical shard allocation and the individual tensor binding before fetch', async () => {
  const source = await checkpointSource(makeCheckpoint());
  const signal = new AbortController().signal;
  await expect(
    loadLiveWeights(source, {...LIMITS, maxBufferSize: 263}, signal, () => {}, LAYOUT)
  ).rejects.toThrow(/buffers\[0\]\.byteLength must be at most maxBufferSize \(263\)/);
  await expect(
    loadLiveWeights(source, {...LIMITS, maxStorageBufferBindingSize: 7}, signal, () => {}, LAYOUT)
  ).rejects.toThrow(
    /buffers\[0\]\.maximumBindingBytes must be at most maxStorageBufferBindingSize \(7\)/
  );
  expect(fetchCheckpoint).not.toHaveBeenCalled();
});

it('rejects a verified unsupported tensor dtype before allocating the float32 shard', async () => {
  const bytes = makeCheckpoint('I16');
  const source = await checkpointSource(bytes);
  const signal = new AbortController().signal;
  const shardAllocation = vi.fn();
  vi.stubGlobal(
    'Float32Array',
    new Proxy(Float32Array, {
      construct(arrayType, args, newTarget) {
        if (args[0] === 66) shardAllocation();
        return Reflect.construct(arrayType, args, newTarget);
      }
    })
  );
  fetchCheckpoint.mockResolvedValueOnce(new Response(bytes));
  await expect(loadLiveWeights(source, LIMITS, signal, () => {}, LAYOUT)).rejects.toThrow(
    /walkaround weights tensor matrix\.dtype must be F32, F16 or BF16/
  );
  expect(fetchCheckpoint).toHaveBeenCalledOnce();
  expect(shardAllocation).not.toHaveBeenCalled();
});

it('honors Camera rig cancellation after verification and before unpacking a warm checkpoint', async () => {
  const bytes = makeCheckpoint();
  const source = await checkpointSource(bytes);
  fetchCheckpoint.mockResolvedValueOnce(new Response(bytes));
  await loadWeights(source, LIMITS, new AbortController().signal, () => {}, LAYOUT);

  const controller = new AbortController();
  const reason = new DOMException('Rig stopped', 'AbortError');
  const report = vi.fn((message: string) => {
    if (message.startsWith('Validating and packing')) controller.abort(reason);
  });
  await expect(loadLiveWeights(source, LIMITS, controller.signal, report, LAYOUT)).rejects.toBe(
    reason
  );
  expect(report.mock.calls.map(([message]) => message)).toEqual([
    'MoGe-2 weights · 100%',
    'Validating and packing MoGe-2 tensors…'
  ]);
  expect(fetchCheckpoint).toHaveBeenCalledOnce();
});

it('does not open media when startup is aborted after the weight promise resolves', async () => {
  const device = {limits: LIMITS} as Device;
  const source = await checkpointSource(makeCheckpoint());
  const controller = new AbortController();
  const reason = new DOMException('Rig startup cancelled', 'AbortError');
  const completedWeights = Promise.resolve({
    layout: LAYOUT,
    shards: [Float32Array.from(EXPECTED_SHARDS[0])]
  });
  const load = vi.fn(() => completedWeights);
  const report = vi.fn();
  const open = vi.spyOn(LiveRig, 'open').mockRejectedValue(new Error('unexpected media open'));
  try {
    const startup = openLiveRig(device, [], source, controller.signal, report, load);
    expect(load).toHaveBeenCalledExactlyOnceWith(source, LIMITS, controller.signal, report);
    controller.abort(reason);
    await expect(startup).rejects.toBe(reason);
    expect(open).not.toHaveBeenCalled();
  } finally {
    open.mockRestore();
  }
});
