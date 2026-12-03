// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
  bbox?: number[];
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
