// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import type {Device} from '@luma.gl/core/api';
import {getRelationship} from '../src/charts/relationship';
import {createRelationshipLagSession} from '../src/inspection/relationship-lag-session';
import {createLagReader, RelationshipLagUnavailable} from '../src/inspection/relationship-lag';
import {getSpatialLag} from '../src/statistics/spatial-lag';

const source = [1, 4];
const weights = {offsets: [0, 1, 2], neighbors: [1, 0]};

it('coalesces visibility changes during initialization and serializes reads on one lease', async () => {
  const pending: ((values: Float64Array) => void)[] = [];
  const read = vi.fn(
    (_horizontal: ArrayLike<number>) => new Promise<Float64Array>(resolve => pending.push(resolve))
  );
  const destroy = vi.fn();
  const open = vi.fn(async () => ({read, destroy}));
  const publish = vi.fn();
  const reader = createLagReader(source, weights, publish, open);
  const first = [1, NaN];
  const last = [NaN, 4];
  reader.update(source);
  reader.update(first);
  await Promise.resolve();
  expect(read).toHaveBeenCalledExactlyOnceWith(first);
  reader.update(source);
  reader.update(last);
  expect(read).toHaveBeenCalledOnce();
  pending[0](Float64Array.of(NaN, NaN));
  await Promise.resolve();
  expect(publish).not.toHaveBeenCalled();
  expect(read).toHaveBeenLastCalledWith(last);
  const result = Float64Array.of(NaN, NaN);
  pending[1](result);
  await Promise.resolve();
  expect(publish).toHaveBeenCalledExactlyOnceWith(last, result);
  reader.update(source);
  reader.destroy();
  expect(destroy).not.toHaveBeenCalled();
  pending[2](Float64Array.of(4, 1));
  await Promise.resolve();
  reader.destroy();
  expect(open).toHaveBeenCalledOnce();
  expect(destroy).toHaveBeenCalledOnce();
  expect(publish).toHaveBeenCalledOnce();
});

it('retires a failed session and routes the latest and future masks to the CPU', async () => {
  const destroy = vi.fn();
  const read = vi.fn(async () => {
    throw new RelationshipLagUnavailable('Input exceeds float32 precision');
  });
  const publish = vi.fn();
  const reader = createLagReader(source, weights, publish, async () => ({read, destroy}));
  reader.update(source);
  await Promise.resolve();
  const filtered = [1, NaN];
  reader.update(filtered);
  await Promise.resolve();
  expect(publish).toHaveBeenCalledExactlyOnceWith(filtered, undefined);
  reader.update(source);
  expect(publish).toHaveBeenLastCalledWith(source, undefined);
  reader.destroy();
  expect(read).toHaveBeenCalledOnce();
  expect(destroy).toHaveBeenCalledOnce();
});

it('preserves an invalid-sum diagnostic in CPU fallback and retries on the next request', async () => {
  const diagnostic = new Error('The GPU spatial lag returned an invalid weighted sum.');
  const destroy = vi.fn();
  const expected = Float64Array.of(4, 1);
  const read = vi.fn(async () => expected).mockRejectedValueOnce(diagnostic);
  const publish = vi.fn();
  const open = vi.fn(async () => ({read, destroy}));
  const reader = createLagReader(source, weights, publish, open);
  try {
    reader.update(source);
    await vi.waitFor(() =>
      expect(publish).toHaveBeenCalledExactlyOnceWith(source, undefined, diagnostic)
    );
    expect(destroy).toHaveBeenCalledOnce();
    const next = [1, NaN];
    reader.update(next);
    await vi.waitFor(() => expect(publish).toHaveBeenLastCalledWith(next, expected));
    expect(open).toHaveBeenCalledTimes(2);
  } finally {
    reader.destroy();
  }
});

it('retains the read failure and retries when retiring the failed session also throws', async () => {
  const diagnostic = new Error('The GPU spatial lag returned an invalid weighted sum.');
  const cleanup = new Error('Lag session cleanup failed.');
  const destroy = vi.fn().mockImplementationOnce(() => {
    throw cleanup;
  });
  const expected = Float64Array.of(4, 1);
  const read = vi.fn(async () => expected).mockRejectedValueOnce(diagnostic);
  const publish = vi.fn();
  const open = vi.fn(async () => ({read, destroy}));
  const reader = createLagReader(source, weights, publish, open);
  try {
    reader.update(source);
    await vi.waitFor(() =>
      expect(publish).toHaveBeenCalledExactlyOnceWith(
        source,
        undefined,
        expect.objectContaining({
          message: expect.stringContaining(diagnostic.message),
          cause: diagnostic,
          errors: [diagnostic, cleanup]
        })
      )
    );
    expect(destroy).toHaveBeenCalledOnce();
    const next = [1, NaN];
    reader.update(next);
    await vi.waitFor(() => expect(publish).toHaveBeenLastCalledWith(next, expected));
    expect(open).toHaveBeenCalledTimes(2);
  } finally {
    reader.destroy();
  }
});

it('releases a late lease and never starts a read after retirement', async () => {
  const destroy = vi.fn();
  const read = vi.fn(async () => Float64Array.of(4, 1));
  const publish = vi.fn();
  const reader = createLagReader(source, weights, publish, async () => ({read, destroy}));
  reader.update(source);
  reader.destroy();
  await Promise.resolve();
  expect(read).not.toHaveBeenCalled();
  expect(publish).not.toHaveBeenCalled();
  expect(destroy).toHaveBeenCalledOnce();
});

it('publishes the CPU fallback on withdrawal and discards a pending read', async () => {
  const lease = new AbortController();
  let resolveRead!: (result: Float64Array) => void;
  const pending = new Promise<Float64Array>(resolve => {
    resolveRead = resolve;
  });
  const destroy = vi.fn();
  const read = vi.fn(() => pending);
  const publish = vi.fn();
  const reader = createLagReader(source, weights, publish, async () => ({
    signal: lease.signal,
    read,
    destroy
  }));
  try {
    reader.update(source);
    await Promise.resolve();
    expect(read).toHaveBeenCalledOnce();
    lease.abort();
    expect(publish).toHaveBeenCalledExactlyOnceWith(source, undefined);
    resolveRead(Float64Array.of(4, 1));
    await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
    expect(publish).toHaveBeenCalledOnce();
    reader.update([1, NaN]);
    expect(read).toHaveBeenCalledOnce();
    expect(publish).toHaveBeenLastCalledWith([1, NaN], undefined);
  } finally {
    reader.destroy();
  }
});

it('rejects unsafe weighted sums before graph creation and keeps the CPU relationship', async () => {
  const device = {
    type: 'webgpu',
    limits: {maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20}
  } as Device;
  const count = 2048;
  const observations = Float64Array.from({length: count + 1}, (_, row) =>
    row === count ? 0 : 1 + (row % 2) * 2 ** -23
  );
  const topology = {
    offsets: Uint32Array.from({length: count + 2}, (_, row) => Math.min(row, count) * 2),
    neighbors: Uint32Array.from({length: 2 * count}, (_, edge) => (edge % 4 === 3 ? 1 : 0))
  };
  const publish = vi.fn();
  const reader = createLagReader(observations, topology, publish, () =>
    createRelationshipLagSession(device, observations, topology)
  );
  try {
    await expect(createRelationshipLagSession(device, observations, topology)).rejects.toThrow(
      /exact weighted sums/
    );
    reader.update(observations);
    await vi.waitFor(() =>
      expect(publish).toHaveBeenCalledExactlyOnceWith(observations, undefined)
    );
    const means = getSpatialLag(observations, topology);
    expect(means[0]).toBe(1);
    expect(means[1]).toBe(1 + 2 ** -24);
    expect(getRelationship(observations, means).summary.pearson).toBeCloseTo(1, 14);
  } finally {
    reader.destroy();
  }
  expect(Math.fround(1 + 2 ** -24)).toBe(1);
  await expect(
    createRelationshipLagSession(device, [1, 2], {
      ...weights,
      weights: [1, 1 + 2 ** -24]
    })
  ).rejects.toThrow(/weights.*float32/);
});

it('switches to CPU during outstanding lag startup and retires a late session once', async () => {
  let withdraw!: () => void;
  let finish!: (session: {read(): Promise<Float64Array>; destroy(): void}) => void;
  const opening = new Promise<Parameters<typeof finish>[0]>(resolve => {
    finish = resolve;
  });
  const publish = vi.fn();
  const read = vi.fn(async () => Float64Array.of(4, 1));
  const destroy = vi.fn();
  const reader = createLagReader(
    source,
    weights,
    publish,
    (_source, _weights, _signal, onWithdraw) => {
      withdraw = onWithdraw;
      return opening;
    }
  );
  reader.update(source);
  withdraw();
  expect(publish).toHaveBeenCalledExactlyOnceWith(source, undefined);
  reader.update([1, NaN]);
  expect(publish).toHaveBeenLastCalledWith([1, NaN], undefined);
  finish({read, destroy});
  await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
  expect(read).not.toHaveBeenCalled();
  expect(publish).toHaveBeenCalledTimes(2);
  reader.destroy();
});
