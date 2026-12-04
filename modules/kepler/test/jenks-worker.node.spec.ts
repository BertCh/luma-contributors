// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import type {
  JenksWorkerRequest,
  NativeJenksWorkerResponse,
  TiledJenksWorkerMessage
} from '../../../examples/deck/kepler-compute/src/native-jenks-breaks';
import {computeJenksBreaksInWorker} from '../../../examples/deck/kepler-compute/src/native-jenks-worker-client';
import {computeTiledJenksBreaks} from '../../../examples/deck/kepler-compute/src/tiled-jenks-breaks';
import {getTiledJenksGPUByteLength} from '../../../examples/deck/kepler-compute/src/tiled-jenks-plan';
import {enumerateJenksThresholds, JENKS_PRECISION_OFFSET} from './jenks-worker-oracle';

class TestJenksWorker {
  static instances: TestJenksWorker[] = [];

  onmessage?: (event: {data: NativeJenksWorkerResponse}) => void;
  onerror?: (event: {message: string}) => void;
  onmessageerror?: () => void;
  request?: JenksWorkerRequest;
  cancelCount = 0;

  constructor(readonly url: URL) {
    TestJenksWorker.instances.push(this);
  }

  postMessage(
    request: JenksWorkerRequest | TiledJenksWorkerMessage,
    transfer: Transferable[] = []
  ): void {
    if ('cancel' in request) {
      this.cancelCount++;
      return;
    }
    this.request = structuredClone(request, {transfer});
  }

  terminate = vi.fn();
}

afterEach(() => {
  TestJenksWorker.instances.length = 0;
  vi.unstubAllGlobals();
});

test('enumeration weights repeated rows and resolves ties from the last split', () => {
  // The two ways of partitioning [0, 1, 2, 2] cost 2/3 and 1/2. Give 2 its own class.
  expect(enumerateJenksThresholds(Float32Array.of(2, 0, 2, 1), 2)).toEqual([2]);
  // Three optimum partitions of five consecutive rows have lengths (1,2,2), (2,1,2), (2,2,1).
  expect(enumerateJenksThresholds(Float32Array.of(4, 0, 3, 1, 2), 3)).toEqual([1, 3]);
  expect(enumerateJenksThresholds(Float32Array.of(7, 7, NaN), 5)).toEqual([]);
  expect(enumerateJenksThresholds(Float32Array.of(-0, 0, 7, 7), 5)).toEqual([7]);
  expect(enumerateJenksThresholds(new Float32Array(0), 5)).toEqual([]);
  // The optimum splits five equal groups of four. Pinned native Jenks uses 11 for the third cut.
  expect(
    enumerateJenksThresholds(
      Float32Array.from({length: 20}, (_, row) => row),
      5
    )
  ).toEqual([4, 8, 12, 16]);
});

test('the float64 oracle rounds both costs to one half on the precision fixture', () => {
  expect((1 + JENKS_PRECISION_OFFSET) ** 2 / 2).toBe(0.5);
  expect((1 - JENKS_PRECISION_OFFSET) ** 2 / 2).toBe(0.5);
  expect(enumerateJenksThresholds(Float32Array.of(-1, JENKS_PRECISION_OFFSET, 1), 2)).toEqual([
    JENKS_PRECISION_OFFSET
  ]);
});

test.each([
  0, 1.5, 129
])('rejects tiled worker classCount %s before opening a device', async classCount => {
  await expect(
    computeTiledJenksBreaks({method: 'tiled-exact', values: new Float32Array(1), classCount})
  ).rejects.toThrow('tiled-jenks classCount must be an integer in [1, 128]');
});

test('rejects more than 16,384 packed worker rows and accepts a valid empty request', async () => {
  await expect(
    computeTiledJenksBreaks({
      method: 'tiled-exact',
      values: new Float32Array(16_385),
      classCount: 2
    })
  ).rejects.toThrow('tiled-jenks values.length must be an integer in [0, 16384]');
  await expect(
    computeTiledJenksBreaks({method: 'tiled-exact', values: new Float32Array(0), classCount: 128})
  ).resolves.toEqual([]);
});

test('the legacy native worker transfers whole arrays and preserves repeated thresholds', async () => {
  vi.stubGlobal('Worker', TestJenksWorker);
  const values = Float32Array.of(1, 2, 2);
  const loadNaturalBreaks = vi.fn();
  const result = computeJenksBreaksInWorker({values, classCount: 4}, loadNaturalBreaks);
  const [worker] = TestJenksWorker.instances;
  expect(worker.url.pathname).toContain('/native-jenks.worker.ts');
  expect(worker.request).toEqual({values: Float32Array.of(1, 2, 2), classCount: 4});
  expect(values.byteLength).toBe(0);
  worker.onmessage?.({data: {breaks: [2, 2, 2]}});
  await expect(result).resolves.toEqual([2, 2, 2]);
  expect(worker.terminate).toHaveBeenCalledOnce();
  expect(loadNaturalBreaks).not.toHaveBeenCalled();
  const borrowed = Float32Array.of(1, 2, 2);
  const borrowedResult = computeJenksBreaksInWorker({values: borrowed, classCount: 4}, undefined, {
    transferValues: false
  });
  const [, borrowingWorker] = TestJenksWorker.instances;
  borrowed[0] = 90;
  expect(borrowingWorker.request?.values).toEqual(Float32Array.of(1, 2, 2));
  borrowingWorker.onmessage?.({data: {breaks: [2, 2, 2]}});
  await expect(borrowedResult).resolves.toEqual([2, 2, 2]);
});

test('the tiled route transfers owned values but snapshots subviews and shared buffers', async () => {
  vi.stubGlobal('Worker', TestJenksWorker);
  const whole = Float32Array.of(0, 1, 2);
  const backing = Float32Array.of(90, 0, 1, 2, 91);
  const shared = new Float32Array(new SharedArrayBuffer(12));
  shared.set(whole);
  for (const values of [whole, backing.subarray(1, 4), shared]) {
    const result = computeJenksBreaksInWorker(
      {method: 'tiled-exact', values, classCount: 2},
      undefined,
      {transferValues: true}
    );
    const worker = TestJenksWorker.instances.at(-1)!;
    expect(worker.url.pathname).toContain('/tiled-jenks.worker.ts');
    expect(worker.request).toEqual({
      method: 'tiled-exact',
      values: Float32Array.of(0, 1, 2),
      classCount: 2
    });
    worker.onmessage?.({data: {breaks: [1]}});
    await expect(result).resolves.toEqual([1]);
  }
  expect(whole.byteLength).toBe(0);
  expect(backing).toEqual(Float32Array.of(90, 0, 1, 2, 91));
  expect(Array.from(shared)).toEqual([0, 1, 2]);
});

test('cancels in-flight worker ownership and ignores its late reply during a replacement', async () => {
  vi.stubGlobal('Worker', TestJenksWorker);
  const controller = new AbortController();
  const cancelled = computeJenksBreaksInWorker(
    {method: 'tiled-exact', values: Float32Array.of(0, 10), classCount: 2},
    undefined,
    {signal: controller.signal}
  );
  const [first] = TestJenksWorker.instances;
  const settled = vi.fn();
  void cancelled.then(settled, settled);
  controller.abort();
  await Promise.resolve();
  await Promise.resolve();
  expect(first.cancelCount).toBe(1);
  expect(first.terminate).not.toHaveBeenCalled();
  expect(settled).not.toHaveBeenCalled();
  const replacement = computeJenksBreaksInWorker({
    method: 'tiled-exact',
    values: Float32Array.of(0, 100),
    classCount: 2
  });
  first.onmessage?.({data: {breaks: [10]}});
  await expect(cancelled).rejects.toMatchObject({name: 'AbortError'});
  expect(first.terminate).toHaveBeenCalledOnce();
  const [, second] = TestJenksWorker.instances;
  expect(second.terminate).not.toHaveBeenCalled();
  second.onmessage?.({data: {breaks: [100]}});
  await expect(replacement).resolves.toEqual([100]);
  expect(second.terminate).toHaveBeenCalledOnce();
  const unsubmitted = Float32Array.of(1, 2);
  await expect(
    computeJenksBreaksInWorker({values: unsubmitted, classCount: 2}, undefined, {
      signal: controller.signal,
      transferValues: true
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  expect(unsubmitted.byteLength).toBe(8);
  expect(TestJenksWorker.instances).toHaveLength(2);
});

test('the combined-cap GPU reservation covers the tile and summary tables and worker buffers', () => {
  const rowCount = 16_384;
  const classCount = 128;
  const tileBytes = 16 * 1024 ** 2;
  const summaryBytes = 11.25 * 1024 ** 2;
  const backpointerBytes = (rowCount + 1) * (classCount + 1) * 4;
  const inputAndOutputBytes = (rowCount + classCount + 2) * 4;
  expect(getTiledJenksGPUByteLength(rowCount, classCount)).toBeGreaterThan(
    tileBytes + summaryBytes + backpointerBytes + inputAndOutputBytes
  );
  expect(getTiledJenksGPUByteLength(0, classCount)).toBe(0);
});

test('a tiled worker failure rejects and terminates without invoking the native fallback', async () => {
  vi.stubGlobal('Worker', TestJenksWorker);
  const native = vi.fn();
  const pending = computeJenksBreaksInWorker(
    {method: 'tiled-exact', values: Float32Array.of(1, 2), classCount: 2},
    native
  );
  const [worker] = TestJenksWorker.instances;
  worker.onmessage?.({data: {error: 'worker device unavailable'}});
  await expect(pending).rejects.toThrow('worker device unavailable');
  expect(worker.terminate).toHaveBeenCalledOnce();
  expect(native).not.toHaveBeenCalled();
});

test('the native fallback snapshots values and skips computation if aborted while loading', async () => {
  vi.stubGlobal('Worker', undefined);
  const compute = vi.fn(() => [4, 4]);
  const request = {values: Float32Array.of(1, 4, 4), classCount: 3};
  const first = computeJenksBreaksInWorker(request, async () => compute);
  request.values[0] = 10;
  request.classCount = 2;
  await expect(first).resolves.toEqual([4, 4]);
  expect(compute).toHaveBeenCalledExactlyOnceWith(Float32Array.of(1, 4, 4), 3);

  const controller = new AbortController();
  let finishLoading!: (implementation: typeof compute) => void;
  const loading = new Promise<typeof compute>(resolve => {
    finishLoading = resolve;
  });
  const cancelled = computeJenksBreaksInWorker(request, () => loading, {signal: controller.signal});
  controller.abort();
  await expect(cancelled).rejects.toMatchObject({name: 'AbortError'});
  finishLoading(compute);
  await loading;
  expect(compute).toHaveBeenCalledOnce();
  await expect(
    computeJenksBreaksInWorker({...request, method: 'tiled-exact'}, async () => compute)
  ).rejects.toThrow('tiled-jenks requires a WebGPU-capable module worker');
  expect(compute).toHaveBeenCalledOnce();
});
