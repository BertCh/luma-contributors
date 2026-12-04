// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {STACItem, STACSearchQuery} from '@loaders.gl/ogc/stac';
import {fetchValidated} from './fetch-cache';
import {EARTH_SEARCH} from './providers';

export type StacEndpoint = {name: string; baseUrl: string};

export type StacAsset = {
  href: string;
  type?: string;
  roles?: string[];
  'raster:bands'?: {scale?: number; offset?: number; nodata?: number | string}[];
  [key: string]: unknown;
};

export type StacItem = {
  type: 'Feature';
  id: string;
  collection?: string;
  bbox?: readonly number[];
  properties: Record<string, unknown>;
  assets: Record<string, StacAsset>;
};

export type StacSearchResult = {
  type: 'FeatureCollection';
  features: StacItem[];
  links: {rel: string; href: string; method?: string}[];
};

type StacOptions = {endpoint?: StacEndpoint; signal?: AbortSignal};

export function fetchStacItem(
  collection: string,
  item: string,
  options?: StacOptions
): Promise<StacItem> {
  return readStacItem(collection, item, ({item}) => item, options);
}

/** Preserve the provider's original metadata bytes for pinned extracts. */
export function fetchStacItemBytes(
  collection: string,
  item: string,
  options?: StacOptions
): Promise<ArrayBuffer> {
  return readStacItem(collection, item, ({bytes}) => bytes, options);
}

async function readStacItem<T>(
  collection: string,
  item: string,
  select: (value: {item: StacItem; bytes: ArrayBuffer}) => T,
  {endpoint = EARTH_SEARCH, signal}: StacOptions = {}
): Promise<T> {
  const url = `${endpoint.baseUrl}/collections/${encodeURIComponent(collection)}/items/${encodeURIComponent(item)}`;
  return fetchValidated(
    endpoint.name,
    url,
    signal,
    async response => {
      const bytes = await response.arrayBuffer();
      const result = JSON.parse(new TextDecoder().decode(bytes)) as StacItem;
      if (
        result?.type !== 'Feature' ||
        result.id !== item ||
        result.collection !== collection ||
        !isObject(result.assets) ||
        !isObject(result.properties)
      ) {
        throw new Error('invalid STAC item response');
      }
      return select({item: result, bytes});
    },
    {cache: true, redirect: 'error'}
  );
}

function isObject(value: unknown): boolean {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value));
}

/** Returns one STAC page, including its next link if the provider paginates the search. */
export async function searchStac(
  search: {
    collections: readonly string[];
    ids?: readonly string[];
    bbox?: readonly [number, number, number, number];
    datetime?: string;
    limit?: number;
  },
  {endpoint = EARTH_SEARCH, signal}: StacOptions = {}
): Promise<StacSearchResult> {
  const query = new URLSearchParams({collections: search.collections.join(',')});
  if (search.ids) query.set('ids', search.ids.join(','));
  if (search.bbox) query.set('bbox', search.bbox.join(','));
  if (search.datetime) query.set('datetime', search.datetime);
  if (search.limit !== undefined) query.set('limit', String(search.limit));
  const url = `${endpoint.baseUrl}/search?${query}`;
  return fetchValidated(
    endpoint.name,
    url,
    signal,
    async response => {
      const result = (await response.json()) as StacSearchResult;
      if (result?.type !== 'FeatureCollection' || !Array.isArray(result.features)) {
        throw new Error('invalid STAC search response');
      }
      return result;
    },
    {redirect: 'error'}
  );
}

/** Stream Earth Search Items in provider order using the published STAC API source. */
export async function* searchEarthSearchItems(query: STACSearchQuery): AsyncGenerator<STACItem> {
  const {signal} = query;
  signal?.throwIfAborted();
  const root = new URL(EARTH_SEARCH.baseUrl);
  const searchPath = `${root.pathname}/search`;
  let currentUrl = root.href;
  try {
    // The public runtime loader constructs the source without a workspace-level core factory.
    const {STACLoader} = await import('@loaders.gl/ogc/stac-loader');
    signal?.throwIfAborted();
    const source = STACLoader.createDataSourceSync(root.href, {
      signal,
      core: {
        attributions: [EARTH_SEARCH.attribution],
        fetch: async (url: string, options?: RequestInit) => {
          signal?.throwIfAborted();
          const destination = new URL(url);
          const isSearch = destination.pathname === searchPath;
          const isRoot = destination.pathname === root.pathname && !destination.search;
          const method = options?.method ?? 'GET';
          if (
            destination.origin !== root.origin ||
            destination.username ||
            destination.password ||
            destination.hash ||
            !(isSearch || isRoot) ||
            !(method === 'GET' || (isSearch && method === 'POST'))
          ) {
            throw new Error('unexpected STAC search destination');
          }
          currentUrl = destination.href;
          return await fetch(currentUrl, {
            ...options,
            // STACSource shares root initialization and supplies no signal for its root fetch.
            // This source is local to one search, so the caller can cancel that fetch too.
            signal,
            redirect: 'error',
            credentials: 'omit'
          });
        }
      }
    });
    for await (const item of source.search(query)) {
      signal?.throwIfAborted();
      yield item;
    }
    signal?.throwIfAborted();
  } catch (error) {
    signal?.throwIfAborted();
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`${EARTH_SEARCH.name} ${currentUrl}: ${message}`, {cause: error});
  }
}
