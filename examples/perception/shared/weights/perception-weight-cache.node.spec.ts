// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {
  PerceptionWeightCache,
  type PerceptionWeightModel,
  type PerceptionWeightProgress
} from './index';

// SHA-256 standard test vector. The delivery layer treats checkpoint bytes as opaque.
const MODEL = {
  id: 'depth',
  url: 'https://weights.example/depth.safetensors?signature=fixture',
  sha256: 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  bytes: 3,
  licence: 'MIT',
  dtype: 'F16'
};
const VERSION = 'fixture-v1';
const CACHE_NAME = `luma-perception-weights-${VERSION}`;

function createCache(version = VERSION, model: PerceptionWeightModel = MODEL) {
  return new PerceptionWeightCache({version, models: [model]});
}

function encode(text: string) {
  return new TextEncoder().encode(text);
}

function streamResponse(...chunks: string[]) {
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encode(chunk));
        controller.close();
      }
    }),
    {headers: {'content-length': '9', 'content-encoding': 'gzip'}}
  );
}

function mockCacheStorage() {
  const versions = new Map<string, Map<string, ArrayBuffer>>();
  const put = vi.fn(async (entries: Map<string, ArrayBuffer>, key: string, response: Response) => {
    entries.set(key, await response.arrayBuffer());
  });
  const open = vi.fn(async (name: string) => {
    const entries = versions.get(name) ?? new Map<string, ArrayBuffer>();
    versions.set(name, entries);
    return {put: (key: string, response: Response) => put(entries, key, response)};
  });
  const match = vi.fn(async (key: string, {cacheName}: {cacheName: string}) => {
    const bytes = versions.get(cacheName)?.get(key);
    return bytes ? new Response(bytes) : undefined;
  });
  const remove = vi.fn(async (name: string) => versions.delete(name));
  vi.stubGlobal('caches', {open, match, delete: remove});
  return {versions, open, put, match, remove};
}

class MockDirectory {
  readonly directories = new Map<string, MockDirectory>();
  readonly files = new Map<string, ArrayBuffer>();

  async getDirectoryHandle(name: string, {create = false} = {}) {
    const directory = this.directories.get(name);
    if (directory) return directory;
    if (!create) throw new DOMException('Missing directory', 'NotFoundError');
    const created = new MockDirectory();
    this.directories.set(name, created);
    return created;
  }

  async getFileHandle(name: string, {create = false} = {}) {
    if (!this.files.has(name)) {
      if (!create) throw new DOMException('Missing file', 'NotFoundError');
      this.files.set(name, new ArrayBuffer(0));
    }
    return {
      getFile: async () => new Blob([this.files.get(name)!]),
      createWritable: async () => {
        let pending: ArrayBuffer | undefined;
        return {
          write: async (bytes: ArrayBuffer) => {
            pending = bytes.slice(0);
          },
          close: async () => {
            if (pending) this.files.set(name, pending);
          },
          abort: async () => {
            pending = undefined;
          }
        };
      }
    };
  }

  async removeEntry(name: string, {recursive = false} = {}) {
    if (!recursive) {
      throw new DOMException('Expected recursive removal', 'InvalidModificationError');
    }
    if (!this.directories.delete(name))
      throw new DOMException('Missing directory', 'NotFoundError');
  }
}

function mockOPFS() {
  const root = new MockDirectory();
  const getDirectory = vi.fn(async () => root);
  vi.stubGlobal('navigator', {storage: {getDirectory}});
  return {root, getDirectory};
}

const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
  vi.stubGlobal('caches', undefined);
  vi.stubGlobal('navigator', undefined);
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('PerceptionWeightCache', () => {
  it.each([
    [{id: ' '}, /id must be a nonempty string/],
    [{url: ''}, /url must be a nonempty string/],
    [{url: 'file:///weights.safetensors'}, /url must resolve to an HTTP or HTTPS URL/],
    [{url: 'https://user:secret@weights.example/'}, /without user credentials/],
    [{sha256: `${MODEL.sha256}\n`}, /sha256 must contain exactly 64 hexadecimal digits/],
    [{bytes: 0}, /bytes must be an integer in \[1, 9007199254740991\]/],
    [{licence: ''}, /licence must be a nonempty string/],
    [{dtype: ''}, /dtype must be a nonempty string/]
  ] as const)('refuses invalid model metadata %j at construction', (override, message) => {
    expect(() => createCache(VERSION, {...MODEL, ...override})).toThrow(message);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('refuses invalid versions, repeated IDs and unknown requests', async () => {
    expect(() => createCache('../previous')).toThrow(
      /perception-weight-cache version must be 1–80/
    );
    expect(() => createCache(`${VERSION}\n`)).toThrow(/perception-weight-cache version/);
    expect(() => new PerceptionWeightCache({version: VERSION, models: [MODEL, MODEL]})).toThrow(
      /perception-weight-cache models\[1\]\.id must be unique/
    );
    await expect(createCache().load('missing')).rejects.toThrow(/modelId must identify a model/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('streams decoded bytes, caches only verified data and returns an independent buffer on a hit', async () => {
    const storage = mockCacheStorage();
    const originPrivateStorage = mockOPFS();
    const original = {...MODEL, sha256: MODEL.sha256.toUpperCase()};
    const cache = createCache(VERSION, original);
    original.url = 'https://other.example/mutated';
    original.bytes = 400;
    fetchMock.mockResolvedValueOnce(streamResponse('a', 'bc'));
    const progress: PerceptionWeightProgress[] = [];
    const bytes = await cache.load('depth', {onProgress: report => progress.push(report)});
    expect(new Uint8Array(bytes)).toEqual(encode('abc'));
    expect(progress).toEqual(
      [0, 1, 3].map(loadedBytes => ({
        modelId: 'depth',
        source: 'network',
        loadedBytes,
        totalBytes: 3
      }))
    );
    expect(fetchMock).toHaveBeenCalledWith(
      MODEL.url,
      expect.objectContaining({
        credentials: 'omit',
        cache: 'no-store',
        referrerPolicy: 'no-referrer'
      })
    );
    expect(storage.put).toHaveBeenCalledOnce();
    expect(originPrivateStorage.root.directories.size).toBe(0);
    expect([...storage.versions.get(CACHE_NAME)!.keys()][0]).not.toContain('signature');

    new Uint8Array(bytes)[0] = 0;
    progress.length = 0;
    const mirror = createCache(VERSION, {...MODEL, url: 'https://mirror.example/fixed'});
    const mirrorBytes = await mirror.load('depth', {onProgress: report => progress.push(report)});
    expect(new Uint8Array(mirrorBytes)).toEqual(encode('abc'));
    expect(progress).toEqual([
      {modelId: 'depth', source: 'cache-storage', loadedBytes: 3, totalBytes: 3}
    ]);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it.each([
    ['ab', /body has 2 bytes, expected 3/],
    ['abcd', /body exceeds manifest bytes \(3\)/],
    ['abd', /response SHA-256 does not match/]
  ] as const)('rejects and never stores invalid network bytes %s', async (body, message) => {
    const storage = mockCacheStorage();
    fetchMock.mockResolvedValueOnce(streamResponse(body));
    await expect(createCache().load('depth')).rejects.toThrow(message);
    expect(storage.put).not.toHaveBeenCalled();
  });

  it('rejects partial HTTP responses even if the body matches the manifest', async () => {
    const storage = mockCacheStorage();
    fetchMock.mockResolvedValueOnce(new Response('abc', {status: 206}));
    await expect(createCache().load('depth')).rejects.toThrow(/full response body \(HTTP 206\)/);
    expect(storage.put).not.toHaveBeenCalled();
  });

  it('revalidates cached bytes of the right length and restores a corrupt entry', async () => {
    const storage = mockCacheStorage();
    fetchMock.mockImplementation(async () => streamResponse('abc'));
    const cache = createCache();
    await cache.load('depth');
    const entries = storage.versions.get(CACHE_NAME)!;
    const [key] = entries.keys();
    entries.set(key, encode('abd').buffer);
    expect(new Uint8Array(await cache.load('depth'))).toEqual(encode('abc'));
    expect(new Uint8Array(entries.get(key)!)).toEqual(encode('abc'));
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('rejects a warm load aborted as its verified bytes are handed to the caller', async () => {
    mockCacheStorage();
    fetchMock.mockResolvedValueOnce(streamResponse('abc'));
    await createCache().load('depth');
    fetchMock.mockClear();

    const controller = new AbortController();
    const reason = new DOMException('Superseded source', 'AbortError');
    const onProgress = vi.fn(() => {
      // The first microtask lets the inner cache hit settle the race. The abort then runs
      // before the public load continuation can hand the buffer to the caller.
      queueMicrotask(() => queueMicrotask(() => controller.abort(reason)));
    });
    await expect(createCache().load('depth', {signal: controller.signal, onProgress})).rejects.toBe(
      reason
    );
    expect(onProgress).toHaveBeenCalledExactlyOnceWith({
      modelId: 'depth',
      source: 'cache-storage',
      loadedBytes: 3,
      totalBytes: 3
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(new Uint8Array(await createCache().load('depth'))).toEqual(encode('abc'));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('falls back to OPFS after a quota failure and reads the fallback on the next request', async () => {
    const storage = mockCacheStorage();
    const {root} = mockOPFS();
    storage.put.mockRejectedValueOnce(new DOMException('Quota', 'QuotaExceededError'));
    fetchMock.mockResolvedValueOnce(streamResponse('abc'));
    await createCache().load('depth');
    const progress = vi.fn();
    const bytes = await createCache().load('depth', {onProgress: progress});
    expect(new Uint8Array(bytes)).toEqual(encode('abc'));
    expect(progress).toHaveBeenCalledExactlyOnceWith({
      modelId: 'depth',
      source: 'opfs',
      loadedBytes: 3,
      totalBytes: 3
    });
    const directory = root.directories.get('luma-perception-weights')?.directories.get(VERSION);
    expect(directory?.files.size).toBe(1);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it('stops an aborted OPFS read before opening the cached file or falling back to network', async () => {
    const controller = new AbortController();
    const reason = new DOMException('Stopped during OPFS lookup', 'AbortError');
    const getFileHandle = vi.fn();
    const namespace = {
      async getDirectoryHandle() {
        controller.abort(reason);
        return {getFileHandle};
      }
    };
    const root = {getDirectoryHandle: async () => namespace};
    vi.stubGlobal('navigator', {storage: {getDirectory: async () => root}});

    await expect(createCache().load('depth', {signal: controller.signal})).rejects.toBe(reason);
    expect(getFileHandle).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('discards verified OPFS bytes when cancelled between staging and commit', async () => {
    const controller = new AbortController();
    const reason = new DOMException('Stopped before OPFS commit', 'AbortError');
    const {root} = mockOPFS();
    const namespace = await root.getDirectoryHandle('luma-perception-weights', {create: true});
    const directory = await namespace.getDirectoryHandle(VERSION, {create: true});
    let markStaged!: () => void;
    let releaseWrite!: () => void;
    const staged = new Promise<void>(resolve => {
      markStaged = resolve;
    });
    const pendingWrite = new Promise<void>(resolve => {
      releaseWrite = resolve;
    });
    const openFile = directory.getFileHandle.bind(directory);
    const close = vi.fn();
    const abort = vi.fn();
    vi.spyOn(directory, 'getFileHandle')
      .mockImplementationOnce(openFile)
      .mockImplementationOnce(async (...args) => {
        const file = await openFile(...args);
        return {
          ...file,
          createWritable: async () => {
            const writer = await file.createWritable();
            return {
              write: async bytes => {
                await writer.write(bytes);
                expect(new Uint8Array(bytes)).toEqual(encode('abc'));
                markStaged();
                await pendingWrite;
              },
              abort: async () => {
                abort();
                await writer.abort();
              },
              close: async () => {
                close();
                await writer.close();
              }
            };
          }
        };
      });
    fetchMock.mockImplementation(async () => streamResponse('abc'));
    const load = createCache().load('depth', {signal: controller.signal});
    const rejected = expect(load).rejects.toBe(reason);
    await Promise.race([staged, load]);
    controller.abort(reason);
    releaseWrite();
    await rejected;
    expect(abort).toHaveBeenCalledOnce();
    expect(close).not.toHaveBeenCalled();
    expect(new Uint8Array(await createCache().load('depth'))).toEqual(encode('abc'));
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('returns verified bytes when both storage APIs are unavailable', async () => {
    fetchMock.mockResolvedValueOnce(streamResponse('abc'));
    expect(new Uint8Array(await createCache().load('depth'))).toEqual(encode('abc'));
  });

  it('fails closed when SubtleCrypto is unavailable', async () => {
    vi.stubGlobal('crypto', undefined);
    await expect(createCache().load('depth')).rejects.toThrow(/crypto\.subtle must be available/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('only evicts explicitly retired versions, in both stores', async () => {
    const storage = mockCacheStorage();
    const {root} = mockOPFS();
    fetchMock.mockImplementation(async () => streamResponse('abc'));
    const retired = createCache('retired');
    storage.put.mockRejectedValueOnce(new DOMException('Quota', 'QuotaExceededError'));
    await retired.load('depth');
    const retiredCache = await storage.open('luma-perception-weights-retired');
    await retiredCache.put('https://perception-weights.invalid/unused', new Response('abc'));
    const current = createCache();
    storage.put.mockRejectedValueOnce(new DOMException('Quota', 'QuotaExceededError'));
    await current.load('depth');
    await storage.open('unrelated');
    await expect(current.evictVersions(['retired', VERSION])).rejects.toThrow(
      /current manifest version/
    );
    expect(storage.remove).not.toHaveBeenCalled();

    await current.evictVersions(['retired', 'retired']);
    expect(storage.remove).toHaveBeenCalledExactlyOnceWith('luma-perception-weights-retired');
    expect(storage.versions.has(CACHE_NAME)).toBe(true);
    expect(storage.versions.has('unrelated')).toBe(true);
    expect(root.directories.get('luma-perception-weights')?.directories.has('retired')).toBe(false);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    vi.stubGlobal('caches', undefined);
    fetchMock.mockClear();
    const progress = vi.fn();
    const bytes = await createCache().load('depth', {onProgress: progress});
    expect(new Uint8Array(bytes)).toEqual(encode('abc'));
    expect(progress).toHaveBeenCalledExactlyOnceWith({
      modelId: 'depth',
      source: 'opfs',
      loadedBytes: 3,
      totalBytes: 3
    });
    expect(fetchMock).not.toHaveBeenCalled();
    await retired.load('depth');
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it('passes the abort signal through fetch, cancels a pending body and skips writes', async () => {
    const storage = mockCacheStorage();
    const cancel = vi.fn();
    const controller = new AbortController();
    const reason = new DOMException('Stopped', 'AbortError');
    let requestCount = 0;
    let markSecondRead!: () => void;
    const secondReadPending = new Promise<void>(resolve => {
      markSecondRead = resolve;
    });
    // With no prefetch, the second pull starts only once the loader has a read pending.
    fetchMock.mockResolvedValueOnce(
      new Response(
        new ReadableStream<Uint8Array>(
          {
            pull(stream) {
              requestCount++;
              if (requestCount === 1) stream.enqueue(encode('a'));
              else markSecondRead();
            },
            cancel
          },
          {highWaterMark: 0}
        )
      )
    );
    const progress = vi.fn<(update: PerceptionWeightProgress) => void>();
    const loading = createCache().load('depth', {signal: controller.signal, onProgress: progress});
    const rejection = expect(loading).rejects.toBe(reason);
    await secondReadPending;
    controller.abort(reason);
    await rejection;
    expect(progress.mock.calls.map(([update]) => update.loadedBytes)).toEqual([0, 1]);
    expect(cancel).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledWith(
      MODEL.url,
      expect.objectContaining({signal: controller.signal})
    );
    expect(storage.put).not.toHaveBeenCalled();
    await expect(createCache().load('depth', {signal: controller.signal})).rejects.toBe(reason);
    expect(fetchMock).toHaveBeenCalledOnce();
  });
});
