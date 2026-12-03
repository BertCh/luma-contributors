// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fetchCached} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/fetch-cache';
import {getPublicUrl} from '../../public-url';
import {
  DISPLAY_RASTER_PATH,
  DISPLAY_RASTERS,
  getDisplayRasterRecord,
  type DisplayRasterSource
} from './display-raster-assets';
import {cacheRaster} from './live-raster-cache';

const loaders = new Map<string, Promise<ArrayBuffer>>();

export function fetchDisplayRaster(file: string, byteLength: number): Promise<ArrayBuffer> {
  const key = `${file}/${byteLength}`;
  let pending = loaders.get(key);
  if (!pending) {
    pending = loadDisplayRaster(file, byteLength).catch(error => {
      loaders.delete(key);
      throw error;
    });
    loaders.set(key, pending);
  }
  return pending;
}

async function loadDisplayRaster(file: string, byteLength: number) {
  const sources = Object.keys(DISPLAY_RASTERS) as DisplayRasterSource[];
  const source = sources.find(name => {
    const definition = DISPLAY_RASTERS[name];
    return 'data' in definition && definition.data === file;
  });
  const provider =
    source === 'worldcover' ? 'ESA WorldCover display' : 'Sentinel-2 / Earth Search display';
  const url = getDisplayUrl(file);
  if (!source) return decodeDisplayRaster(provider, url, byteLength);

  const recordUrl = getDisplayUrl(getDisplayRasterRecord(source));
  let digest: string;
  try {
    const response = await fetch(recordUrl, {cache: 'no-cache'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const record = await response.json();
    digest = record.assets?.[file]?.sha256;
    if (typeof digest !== 'string' || !/^[a-f0-9]{64}$/.test(digest)) {
      throw new Error(`missing SHA-256 for ${file}`);
    }
  } catch (error) {
    throw new Error(`${provider} ${recordUrl}: ${String(error)}`, {cause: error});
  }
  url.searchParams.set('revision', digest);
  return cacheRaster(`${file}-${digest}`, byteLength, () =>
    decodeDisplayRaster(provider, url, byteLength)
  )();
}

function getDisplayUrl(file: string): URL {
  return new URL(getPublicUrl(`${DISPLAY_RASTER_PATH}/${file}`), globalThis.location.href);
}

async function decodeDisplayRaster(provider: string, url: URL, byteLength: number) {
  const response = await fetchCached(provider, url.href, undefined, false);
  try {
    const transferred = await response.arrayBuffer();
    // Static servers may either deliver the archive as-is or set Content-Encoding.
    const marker = new Uint8Array(transferred, 0, Math.min(2, transferred.byteLength));
    const decoded =
      marker[0] === 0x1f && marker[1] === 0x8b
        ? await new Response(
            new Blob([transferred]).stream().pipeThrough(new DecompressionStream('gzip'))
          ).arrayBuffer()
        : transferred;
    if (decoded.byteLength !== byteLength)
      throw new Error(`expected ${byteLength} decoded bytes, got ${decoded.byteLength}`);
    return decoded;
  } catch (error) {
    throw new Error(`${provider} ${url}: ${String(error)}`, {cause: error});
  }
}
