// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {BaseClient, BaseResponse, fromCustomClient} from 'geotiff';
import type {BlockedSourceOptions, GeoTIFF, RemoteSourceOptions} from 'geotiff';
import {fetchCachedRange} from '../../examples/deck/spatial-analysis-showcase/src/data/remote/fetch-cache';

const RANGE_OPTIONS: RemoteSourceOptions & BlockedSourceOptions = {
  blockSize: 65536,
  cacheSize: 256
};

/** Read a trusted archive URL. The range fetcher rejects redirects and validates the ranges. */
export async function readRangeGeoTiff<Value>(
  provider: string,
  url: URL,
  read: (archive: GeoTIFF) => Promise<Value>
): Promise<Value> {
  let archive: GeoTIFF | undefined;
  try {
    archive = await openRangeGeoTiff(provider, url);
    return await read(archive);
  } catch (error) {
    throw new Error(`${provider} ${url}: ${String(error)}`, {cause: error});
  } finally {
    await archive?.close();
  }
}

function openRangeGeoTiff(provider: string, url: URL) {
  return fromCustomClient(
    new (class extends BaseClient {
      override async request(options?: RequestInit) {
        const range = new Headers(options?.headers).get('Range');
        if (!range) throw new Error(`${provider} ${url}: expected a TIFF byte range`);
        const {bytes, headers} = await fetchCachedRange(
          provider,
          url.href,
          range,
          options?.signal ?? undefined,
          false
        );
        return new (class extends BaseResponse {
          override get status() {
            return 206;
          }
          override getHeader(name: string) {
            return headers.get(name) ?? undefined;
          }
          override getData() {
            return Promise.resolve(bytes);
          }
        })();
      }
    })(url.href),
    RANGE_OPTIONS
  );
}
