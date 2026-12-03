// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {REMOTE_CACHE_NAME} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/fetch-cache';
import {getPublicUrl} from '../../public-url';

/** Coalesce callers and cache the compact result of assembling several provider responses. */
export function cacheRaster(
  key: string,
  byteLength: number,
  load: () => Promise<ArrayBuffer>
): () => Promise<ArrayBuffer> {
  let pending: Promise<ArrayBuffer> | undefined;
  return () => {
    pending ??= readOrLoad().catch(error => {
      pending = undefined;
      throw error;
    });
    return pending;
  };

  async function readOrLoad() {
    const cache = await globalThis.caches?.open(REMOTE_CACHE_NAME).catch(() => undefined);
    const url = getPublicUrl(`data/.cache/${key}`);
    const match = await cache
      ?.match(url)
      .then(response => response?.arrayBuffer())
      .catch(() => undefined);
    if (match?.byteLength === byteLength) return match;
    if (match) await cache?.delete(url).catch(() => undefined);
    const bytes = await load();
    if (bytes.byteLength !== byteLength) {
      throw new Error(`${key}: expected ${byteLength} raster bytes, got ${bytes.byteLength}`);
    }
    await cache?.put(url, new Response(bytes)).catch(() => undefined);
    return bytes;
  }
}
