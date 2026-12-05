// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {expect, it, vi} from 'vitest';
import {PerceptionWeightCache, type PerceptionWeightProgress} from './index';

const MODEL = {
  id: 'fixture',
  url: 'https://weights.example/fixture.safetensors',
  sha256: 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  bytes: 3,
  licence: 'MIT',
  dtype: 'F16'
};

it.each([
  'cache-storage',
  'opfs'
] as const)('reuses and repairs verified bytes through native %s', async source => {
  const version = `browser-fixture-${source}`;
  const maintenance = new PerceptionWeightCache({version: 'browser-fixture-cleanup', models: []});
  await maintenance.evictVersions([version]);
  const realFetch = globalThis.fetch.bind(globalThis);
  const fetchCheckpoint = vi.fn(async () => new Response('abc'));
  vi.stubGlobal('fetch', (input: RequestInfo | URL, options?: RequestInit) =>
    input === MODEL.url ? fetchCheckpoint() : realFetch(input, options)
  );
  if (source === 'opfs') vi.stubGlobal('caches', undefined);
  const progress = vi.fn<(update: PerceptionWeightProgress) => void>();
  const manifest = {version, models: [MODEL]};
  try {
    const bytes = await new PerceptionWeightCache(manifest).load(MODEL.id);
    expect([...new Uint8Array(bytes)]).toEqual([97, 98, 99]);
    new Uint8Array(bytes)[0] = 0;
    const cached = await new PerceptionWeightCache(manifest).load(MODEL.id, {onProgress: progress});
    expect([...new Uint8Array(cached)]).toEqual([97, 98, 99]);
    expect(progress.mock.calls).toEqual([
      [{modelId: MODEL.id, source, loadedBytes: 3, totalBytes: 3}]
    ]);
    expect(fetchCheckpoint).toHaveBeenCalledTimes(1);

    const key = `${MODEL.sha256}-${MODEL.bytes}`;
    if (source === 'cache-storage') {
      const storage = await caches.open(`luma-perception-weights-${version}`);
      await storage.put(`https://perception-weights.invalid/${key}`, new Response('abd'));
    } else {
      const root = await navigator.storage.getDirectory();
      const namespace = await root.getDirectoryHandle('luma-perception-weights');
      const folder = await namespace.getDirectoryHandle(version);
      const file = await folder.getFileHandle(key);
      const writer = await file.createWritable();
      await writer.write('abd');
      await writer.close();
    }

    // The stored body and first retry have the right length and wrong digests.
    progress.mockClear();
    fetchCheckpoint.mockResolvedValueOnce(new Response('abe'));
    await expect(
      new PerceptionWeightCache(manifest).load(MODEL.id, {onProgress: progress})
    ).rejects.toThrow(/response SHA-256 does not match/);
    expect(progress.mock.calls.map(([update]) => update.source)).toEqual(['network', 'network']);
    expect(fetchCheckpoint).toHaveBeenCalledTimes(2);
    const repaired = await new PerceptionWeightCache(manifest).load(MODEL.id);
    expect([...new Uint8Array(repaired)]).toEqual([97, 98, 99]);
    expect(fetchCheckpoint).toHaveBeenCalledTimes(3);
    progress.mockClear();
    const warm = await new PerceptionWeightCache(manifest).load(MODEL.id, {onProgress: progress});
    expect([...new Uint8Array(warm)]).toEqual([97, 98, 99]);
    expect(progress.mock.calls).toEqual([
      [{modelId: MODEL.id, source, loadedBytes: 3, totalBytes: 3}]
    ]);
    expect(fetchCheckpoint).toHaveBeenCalledTimes(3);

    await maintenance.evictVersions([version]);
    await new PerceptionWeightCache(manifest).load(MODEL.id);
    expect(fetchCheckpoint).toHaveBeenCalledTimes(4);
  } finally {
    vi.unstubAllGlobals();
    await maintenance.evictVersions([version]);
  }
});
