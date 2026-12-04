// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it, vi} from 'vitest';
import type {DatasetManifest} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import {
  readSentinelTiles,
  readSentinelWindow,
  searchSentinelScenes,
  SENTINEL_C1_COLLECTION,
  type SentinelCollection
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import recording from './sentinel-stac-recording.json';
import {
  getSentinelReplayResponse,
  SENTINEL_REPLAY_GRID,
  SENTINEL_REPLAY_QUERY,
  SENTINEL_REPLAY_ROOT,
  SENTINEL_REPLAY_SEARCH
} from './sentinel-stac-reference';

const firstItem = recording.pages[0].features[0];
const nextLink = recording.pages[0].links[0];

async function collect<T>(source: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of source) items.push(item);
  return items;
}

function stubSearch(respond = getSentinelReplayResponse) {
  const fetchMock = vi.fn(async (href: string, options?: RequestInit) => {
    options?.signal?.throwIfAborted();
    const response = respond(new URL(href));
    if (!response) throw new Error(`Unexpected fixture request ${href}`);
    return response;
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

it('matches the two-page selection and retains the original COG metadata', async () => {
  const fetchMock = stubSearch();
  const scenes = await collect(searchSentinelScenes(SENTINEL_REPLAY_QUERY));
  expect(
    scenes.map(({item, getAsset}) => ({
      id: item.id,
      collection: item.collection,
      red: getAsset('red').href,
      nir: getAsset('nir').href
    }))
  ).toEqual(recording.expectedSelection);
  expect(scenes[0].item).toEqual(firstItem);
  expect(scenes[0].getAsset('red')).toMatchObject(firstItem.assets.red);
  expect(scenes[0].credit).toMatchObject({
    attribution: 'Contains modified Copernicus Sentinel data, served by Element 84 Earth Search',
    license: 'Copernicus Sentinel data terms'
  });
  expect(fetchMock).toHaveBeenCalledTimes(3);
  const firstRequest = new URL(fetchMock.mock.calls[1][0]);
  expect(Object.fromEntries(firstRequest.searchParams)).toEqual({
    collections: 'sentinel-2-l2a',
    ids: SENTINEL_REPLAY_QUERY.ids.join(','),
    bbox: SENTINEL_REPLAY_QUERY.bbox.join(','),
    datetime: SENTINEL_REPLAY_QUERY.datetime,
    limit: '1'
  });
  expect(fetchMock).toHaveBeenLastCalledWith(
    nextLink.href,
    expect.objectContaining({method: 'GET'})
  );
  for (const [, options] of fetchMock.mock.calls) {
    expect(options).toMatchObject({redirect: 'error', credentials: 'omit'});
  }
});

it.each([
  'catalog search link',
  'page link',
  'wrong API path'
])('refuses an unexpected %s', async link => {
  const foreign =
    link === 'wrong API path'
      ? `${SENTINEL_REPLAY_ROOT}/collections`
      : 'https://untrusted.example/v1/search';
  const fetchMock = stubSearch(destination => {
    if (destination.href === SENTINEL_REPLAY_ROOT && link === 'catalog search link') {
      return Response.json({...recording.root, links: [{rel: 'search', href: foreign}]});
    }
    if (destination.pathname === '/v1/search') {
      return Response.json({...recording.pages[0], links: [{...nextLink, href: foreign}]});
    }
    return getSentinelReplayResponse(destination);
  });
  const result = collect(searchSentinelScenes(SENTINEL_REPLAY_QUERY));
  await expect(result).rejects.toThrow('unexpected STAC search destination');
  await expect(result).rejects.toHaveProperty(
    'message',
    `Earth Search ${fetchMock.mock.lastCall?.[0]}: unexpected STAC search destination`
  );
  expect(fetchMock).toHaveBeenCalledTimes(link === 'catalog search link' ? 1 : 2);
});

it.each([
  SENTINEL_REPLAY_ROOT,
  nextLink.href
])('reports invalid JSON at %s with its cause', async href => {
  stubSearch(destination =>
    destination.href === href ? new Response('{"type":') : getSentinelReplayResponse(destination)
  );
  await expect(collect(searchSentinelScenes(SENTINEL_REPLAY_QUERY))).rejects.toMatchObject({
    message: expect.stringContaining(`Earth Search ${href}: `),
    cause: expect.any(SyntaxError)
  });
});

it('omits an empty ID filter and accepts a bounding-box match', async () => {
  const fetchMock = stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({...recording.pages[0], links: []})
      : getSentinelReplayResponse(destination)
  );
  const {bbox} = SENTINEL_REPLAY_QUERY;
  const scenes = await collect(searchSentinelScenes({ids: [], bbox}));
  expect(scenes.map(({item}) => item.id)).toEqual([firstItem.id]);
  const request = new URL(fetchMock.mock.calls[1][0]);
  expect(request.searchParams.has('ids')).toBe(false);
  expect(request.searchParams.get('bbox')).toBe(bbox.join(','));
});

it('rejects an unsupported collection before opening the catalog', async () => {
  const fetchMock = stubSearch();
  await expect(
    searchSentinelScenes({collection: 'other' as SentinelCollection}).next()
  ).rejects.toThrow(`Earth Search ${SENTINEL_REPLAY_SEARCH}: unsupported Sentinel collection`);
  expect(fetchMock).not.toHaveBeenCalled();
});

it.each([
  {collection: 'other'},
  {id: 'unrequested-item'},
  {id: ''},
  {properties: null}
])('rejects a malformed or wrong Item (%j)', async override => {
  stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({...recording.pages[0], features: [{...firstItem, ...override}]})
      : getSentinelReplayResponse(destination)
  );
  await expect(searchSentinelScenes(SENTINEL_REPLAY_QUERY).next()).rejects.toThrow(
    `Earth Search ${SENTINEL_REPLAY_SEARCH}: invalid Sentinel search item identity or properties`
  );
});

it('uses the collection policy for missing, JP2 and mislabeled COG assets', async () => {
  const collectionOneHref =
    'https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/sentinel-2-c1-l2a/test/B08.tif';
  stubSearch(destination => {
    if (destination.pathname !== '/v1/search') return getSentinelReplayResponse(destination);
    expect(destination.searchParams.get('collections')).toBe(SENTINEL_C1_COLLECTION);
    return Response.json({
      type: 'FeatureCollection',
      features: [
        {
          ...firstItem,
          collection: SENTINEL_C1_COLLECTION,
          assets: {...firstItem.assets, nir: {...firstItem.assets.nir, href: collectionOneHref}}
        }
      ],
      links: []
    });
  });
  const [scene] = await collect(searchSentinelScenes({collection: SENTINEL_C1_COLLECTION}));
  expect(scene.getAsset('nir').href).toBe(collectionOneHref);
  expect(() => scene.getAsset('unavailable')).toThrow('missing unavailable asset');
  expect(() => scene.getAsset('red-jp2')).toThrow('unexpected COG asset destination');
  expect(() => scene.getAsset('red')).toThrow('unexpected COG asset destination');
});

it.each([
  {itemEpsg: 32611, assetProjection: {}, expected: 'EPSG:32611'},
  {itemEpsg: 32610, assetProjection: {'proj:code': 'EPSG:32611'}, expected: 'EPSG:32611'},
  {itemEpsg: 32610, assetProjection: {'proj:epsg': null}, expected: 'an unknown CRS'},
  {itemEpsg: null, assetProjection: {}, expected: 'an unknown CRS'}
])('refuses $expected before fetching a COG with the same numeric affine', async ({
  itemEpsg,
  assetProjection,
  expected
}) => {
  const fetchMock = stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({
          ...recording.pages[0],
          features: [
            {
              ...firstItem,
              properties: {...firstItem.properties, 'proj:epsg': itemEpsg},
              assets: {...firstItem.assets, red: {...firstItem.assets.red, ...assetProjection}}
            }
          ],
          links: []
        })
      : getSentinelReplayResponse(destination)
  );
  const [scene] = await collect(searchSentinelScenes(SENTINEL_REPLAY_QUERY));
  const asset = scene.getAsset('red');
  expect(asset['proj:transform']).toEqual(firstItem.assets.red['proj:transform']);
  expect(asset['proj:shape']).toEqual(firstItem.assets.red['proj:shape']);
  await expect(readSentinelWindow(asset, SENTINEL_REPLAY_GRID)).rejects.toThrow(
    `Earth Search ${asset.href}: expected Sentinel asset CRS EPSG:32610, got ${expected}`
  );
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it.each(['root', 'next page'])('forwards cancellation to the %s request', async request => {
  const controller = new AbortController();
  const reason = new DOMException('scene cancelled', 'AbortError');
  const fetchMock = vi.fn(async (href: string, options?: RequestInit) => {
    const destination = new URL(href);
    if (request === 'root' ? href === SENTINEL_REPLAY_ROOT : destination.searchParams.has('next')) {
      controller.abort(reason);
      options?.signal?.throwIfAborted();
    }
    return getSentinelReplayResponse(destination)!;
  });
  vi.stubGlobal('fetch', fetchMock);
  await expect(
    collect(searchSentinelScenes(SENTINEL_REPLAY_QUERY, controller.signal))
  ).rejects.toBe(reason);
  expect(fetchMock).toHaveBeenCalledTimes(request === 'root' ? 1 : 3);
  expect(fetchMock.mock.lastCall?.[1]?.signal).toBe(controller.signal);
});

it('does not yield another buffered result once the caller aborts', async () => {
  stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({
          type: 'FeatureCollection',
          features: recording.pages.flatMap(page => page.features),
          links: []
        })
      : getSentinelReplayResponse(destination)
  );
  const controller = new AbortController();
  const scenes = searchSentinelScenes(SENTINEL_REPLAY_QUERY, controller.signal);
  expect((await scenes.next()).value).toMatchObject({item: {id: firstItem.id}});
  const reason = new DOMException('no more scenes', 'AbortError');
  controller.abort(reason);
  await expect(scenes.next()).rejects.toBe(reason);
});

function getDisplayManifest(
  searchDisplayItems: boolean,
  ids = recording.query.ids
): DatasetManifest {
  return {
    id: 'dixie-test',
    version: 1,
    kind: 'raster',
    bbox: [...SENTINEL_REPLAY_QUERY.bbox],
    raster: {
      file: 'red.bin',
      encoding: 'float32-bin',
      width: 2,
      height: 2,
      bounds: [...SENTINEL_REPLAY_QUERY.bbox]
    },
    remote: {
      'red.bin': {
        kind: 'module',
        providers: ['earth-search'],
        parameters: {searchDisplayItems, displayItems: {acquisition: ids}}
      }
    }
  };
}

it('uses a shared Item grid and preserves an individual band transform', async () => {
  const shape = [2, 3];
  const transform = [10, 0, 600000, 0, -10, 4500000];
  const infraredTransform = [10, 0, 600010, 0, -10, 4500000];
  stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({
          type: 'FeatureCollection',
          links: [],
          features: [
            {
              ...firstItem,
              properties: {
                ...firstItem.properties,
                'proj:shape': shape,
                'proj:transform': transform
              },
              assets: {
                red: {href: firstItem.assets.red.href},
                nir: {href: firstItem.assets.nir.href, 'proj:transform': infraredTransform}
              }
            }
          ]
        })
      : getSentinelReplayResponse(destination)
  );
  const [tile] = await collect(
    readSentinelTiles(getDisplayManifest(true, [firstItem.id]), 'acquisition', SENTINEL_REPLAY_GRID)
  );
  expect(tile.grid).toEqual(SENTINEL_REPLAY_GRID);
  expect(tile.item.assets['red']).toEqual({href: firstItem.assets.red.href});
  expect(tile.getAsset('red')).toMatchObject({'proj:shape': shape, 'proj:transform': transform});
  expect(tile.getAsset('nir')).toMatchObject({
    'proj:shape': shape,
    'proj:transform': infraredTransform
  });
});

it.each([
  false,
  true
])('keeps manifest mosaic precedence with searchDisplayItems=%s', async search => {
  vi.stubGlobal('caches', undefined);
  const fetchMock = stubSearch(destination => {
    const item = recording.pages
      .flatMap(page => page.features)
      .find(candidate =>
        candidate.links.some(link => link.rel === 'self' && link.href === destination.href)
      );
    return item ? Response.json(item) : getSentinelReplayResponse(destination);
  });
  const tiles = await collect(
    readSentinelTiles(getDisplayManifest(search), 'acquisition', SENTINEL_REPLAY_GRID)
  );
  expect(tiles.map(({item, row, column, grid}) => ({id: item.id, row, column, grid}))).toEqual(
    recording.query.ids.map(id => ({id, row: 0, column: 0, grid: SENTINEL_REPLAY_GRID}))
  );
  expect(fetchMock).toHaveBeenCalledTimes(search ? 3 : 2);
  expect(fetchMock.mock.calls[0][0] === SENTINEL_REPLAY_ROOT).toBe(search);
});

it('carries each searched band CRS through the tiles consumed by display recipes', async () => {
  const fetchMock = stubSearch(destination =>
    destination.href === nextLink.href
      ? Response.json({
          ...recording.pages[1],
          features: recording.pages[1].features.map(item => ({
            ...item,
            assets: {...item.assets, nir: {...item.assets.nir, 'proj:epsg': 32611}}
          }))
        })
      : getSentinelReplayResponse(destination)
  );
  const [firstTile] = await collect(
    readSentinelTiles(getDisplayManifest(true), 'acquisition', SENTINEL_REPLAY_GRID)
  );
  await expect(readSentinelWindow(firstTile.getAsset('nir'), firstTile.grid)).rejects.toThrow(
    'expected Sentinel asset CRS EPSG:32610, got EPSG:32611'
  );
  expect(fetchMock).toHaveBeenCalledTimes(3);
});

it.each([
  'duplicate',
  'missing'
])('refuses %s pinned results before yielding tiles', async problem => {
  stubSearch(destination =>
    destination.pathname === '/v1/search'
      ? Response.json({
          type: 'FeatureCollection',
          features: problem === 'duplicate' ? [firstItem, firstItem] : [firstItem],
          links: []
        })
      : getSentinelReplayResponse(destination)
  );
  await expect(
    readSentinelTiles(getDisplayManifest(true), 'acquisition', SENTINEL_REPLAY_GRID).next()
  ).rejects.toThrow(`${problem} Sentinel item`);
});
