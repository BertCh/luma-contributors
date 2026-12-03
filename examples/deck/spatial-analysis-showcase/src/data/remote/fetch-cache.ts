// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const REMOTE_CACHE_NAME = 'luma-contributors-remote-v2';

type FetchOptions = {
  cache?: boolean;
  range?: string;
  redirect?: RequestRedirect;
};

/** Fetch a response without storing it in Cache Storage. */
export function fetchCached(
  provider: string,
  url: string,
  signal?: AbortSignal,
  _cache?: false
): Promise<Response> {
  return fetchResponse(provider, url, signal, {}, async response => response);
}

/** Decode and validate both cached and network responses before accepting them. */
export function fetchValidated<T>(
  provider: string,
  url: string,
  signal: AbortSignal | undefined,
  decode: (response: Response) => Promise<T>,
  options: FetchOptions = {cache: true}
): Promise<T> {
  return fetchResponse(provider, url, signal, options, decode);
}

export async function fetchCachedRange(
  provider: string,
  url: string,
  range: string,
  signal: AbortSignal | undefined,
  cache: boolean
): Promise<{bytes: ArrayBuffer; headers: Headers}> {
  const options = {cache, range, redirect: 'error'} as const;
  try {
    return await fetchValidated(provider, url, signal, decodeRange, options);
  } catch (error) {
    signal?.throwIfAborted();
    if (!(error instanceof Error) || !(error.cause instanceof TypeError)) throw error;
    return fetchValidated(provider, url, signal, decodeRange, options);
  }

  async function decodeRange(response: Response) {
    const bytes = await response.arrayBuffer();
    const [start, end] = range.slice('bytes='.length).split('-').map(Number);
    const contentRange = response.headers.get('Content-Range');
    const contentLength = response.headers.get('Content-Length');
    // Some CORS providers expose Content-Length but not Content-Range.
    const interval = contentRange && /^bytes (\d+)-(\d+)\/(\d+)$/.exec(contentRange);
    if (
      !bytes.byteLength ||
      bytes.byteLength > end - start + 1 ||
      (contentLength !== null && bytes.byteLength !== Number(contentLength)) ||
      (contentRange !== null &&
        (!interval ||
          Number(interval[1]) !== start ||
          Number(interval[2]) !== Math.min(end, Number(interval[3]) - 1) ||
          bytes.byteLength !== Number(interval[2]) - start + 1))
    ) {
      throw new Error('Invalid COG range response');
    }
    return {bytes, headers: response.headers};
  }
}

async function fetchResponse<T>(
  provider: string,
  url: string,
  signal: AbortSignal | undefined,
  {cache: useCache, range, redirect}: FetchOptions,
  decode: (response: Response) => Promise<T>
): Promise<T> {
  signal?.throwIfAborted();
  const cacheKey = new URL(url);
  // Keep short-lived SAS credentials out of Cache Storage and diagnostics.
  if (cacheKey.searchParams.has('sig')) cacheKey.search = '';
  const displayUrl = cacheKey.href;
  if (range) cacheKey.searchParams.set('__showcase_byte_range', range);
  const cache = useCache
    ? await globalThis.caches?.open(REMOTE_CACHE_NAME).catch(() => undefined)
    : undefined;
  const cached = await cache?.match(cacheKey.href).catch(() => undefined);
  if (cached) {
    try {
      const result = await decode(cached);
      signal?.throwIfAborted();
      return result;
    } catch {
      signal?.throwIfAborted();
      await cache?.delete(cacheKey.href).catch(() => {});
    }
  }

  let copy: Response | undefined;
  try {
    const response = await fetch(url, {
      signal,
      redirect,
      cache: useCache ? 'reload' : undefined,
      headers: range ? {Range: range} : undefined
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const expectedStatus = range ? 206 : 200;
    if (response.status !== expectedStatus)
      throw new Error(`Expected HTTP ${expectedStatus}, got ${response.status}`);
    if (cache) copy = response.clone();
    const result = await decode(response);
    signal?.throwIfAborted();
    if (cache && copy) {
      const entry = range ? new Response(copy.body, {headers: copy.headers}) : copy;
      void cache.put(cacheKey.href, entry).catch(() => {});
    }
    return result;
  } catch (error) {
    void copy?.body?.cancel().catch(() => {});
    signal?.throwIfAborted();
    throw new Error(`${provider} ${displayUrl}: ${String(error)}`, {cause: error});
  }
}
