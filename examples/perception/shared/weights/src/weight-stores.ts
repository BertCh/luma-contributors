// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

const CACHE_PREFIX = 'luma-perception-weights-';
const OPFS_ROOT = 'luma-perception-weights';

type WeightStore = {
  source: 'cache-storage' | 'opfs';
  read(
    version: string,
    key: string,
    signal?: AbortSignal
  ): Promise<ReadableStream<Uint8Array> | undefined>;
  write(version: string, key: string, bytes: ArrayBuffer, signal?: AbortSignal): Promise<boolean>;
  evict(version: string): Promise<void>;
};

/** Synthetic HTTP key for Cache Storage. Only the manifest URL is fetched. */
function getCacheKey(key: string): string {
  return `https://perception-weights.invalid/${key}`;
}

function isMissingEntry(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'NotFoundError';
}

async function openOPFSRoot(create: boolean, signal?: AbortSignal) {
  const root = await globalThis.navigator?.storage?.getDirectory?.();
  signal?.throwIfAborted();
  return root?.getDirectoryHandle(OPFS_ROOT, {create});
}

export const WEIGHT_STORES: readonly WeightStore[] = [
  {
    source: 'cache-storage',
    async read(version, key) {
      const response = await globalThis.caches?.match(getCacheKey(key), {
        cacheName: `${CACHE_PREFIX}${version}`
      });
      return response?.body ?? undefined;
    },
    async write(version, key, bytes, signal) {
      const cache = await globalThis.caches?.open(`${CACHE_PREFIX}${version}`);
      signal?.throwIfAborted();
      if (!cache) return false;
      await cache.put(getCacheKey(key), new Response(bytes));
      return true;
    },
    async evict(version) {
      await globalThis.caches?.delete(`${CACHE_PREFIX}${version}`);
    }
  },
  {
    source: 'opfs',
    async read(version, key, signal) {
      try {
        const root = await openOPFSRoot(false, signal);
        signal?.throwIfAborted();
        const folder = await root?.getDirectoryHandle(version);
        signal?.throwIfAborted();
        const handle = await folder?.getFileHandle(key);
        signal?.throwIfAborted();
        const file = await handle?.getFile();
        signal?.throwIfAborted();
        return file?.stream();
      } catch (error) {
        if (isMissingEntry(error)) return undefined;
        throw error;
      }
    },
    async write(version, key, bytes, signal) {
      const root = await openOPFSRoot(true, signal);
      signal?.throwIfAborted();
      if (!root) return false;
      const folder = await root.getDirectoryHandle(version, {create: true});
      signal?.throwIfAborted();
      const handle = await folder.getFileHandle(key, {create: true});
      signal?.throwIfAborted();
      const writer = await handle.createWritable();
      try {
        signal?.throwIfAborted();
        await writer.write(bytes);
        signal?.throwIfAborted();
        await writer.close();
      } catch (error) {
        // Closing publishes the bytes. Abort discards staged writes, including a partial write.
        await writer.abort().catch(() => undefined);
        throw error;
      }
      return true;
    },
    async evict(version) {
      try {
        const root = await openOPFSRoot(false);
        await root?.removeEntry(version, {recursive: true});
      } catch (error) {
        if (!isMissingEntry(error)) throw error;
      }
    }
  }
];

export type PerceptionWeightSource = 'network' | WeightStore['source'];
