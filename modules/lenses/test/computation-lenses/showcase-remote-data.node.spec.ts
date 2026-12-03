// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import {
  resolveShowcaseDataPath,
  routeShowcaseFixtures
} from '../../../../test/utils/showcase-fixtures.mjs';
import {describe, expect, it, vi} from 'vitest';
import type {
  DatasetManifest,
  ModuleRemoteRecipe,
  XyzMosaicRecipe
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import {
  fetchBytes,
  getDataFileUrl
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/loaders';
import {loadDeliveredRaster} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/display-delivery';
import {fetchCachedRange} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/fetch-cache';
import {fetchStacItem} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/stac';
import {XYZ_PROVIDERS} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/providers';
import {loadRemoteFile} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes';
import rebuildDixieFire from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes/dixie-fire';
import {validateRemoteManifest} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/manifest-schema.mjs';
import {
  decodeTerrariumElevation,
  processTerrarium,
  quantiseTerrariumElevation
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/terrarium';
import {
  fetchXyzMosaic,
  getXyzTiles
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/xyz';

describe('showcase live tiles', () => {
  it('crops a window across tile boundaries with matching source and destination offsets', () => {
    expect(getXyzTiles(2, 512, [511, 1022, 517, 5])).toEqual([
      {
        tileX: 0,
        tileY: 1,
        sourceX: 511,
        sourceY: 510,
        destinationX: 0,
        destinationY: 0,
        width: 1,
        height: 2
      },
      {
        tileX: 1,
        tileY: 1,
        sourceX: 0,
        sourceY: 510,
        destinationX: 1,
        destinationY: 0,
        width: 512,
        height: 2
      },
      {
        tileX: 2,
        tileY: 1,
        sourceX: 0,
        sourceY: 510,
        destinationX: 513,
        destinationY: 0,
        width: 4,
        height: 2
      },
      {
        tileX: 0,
        tileY: 2,
        sourceX: 511,
        sourceY: 0,
        destinationX: 0,
        destinationY: 2,
        width: 1,
        height: 3
      },
      {
        tileX: 1,
        tileY: 2,
        sourceX: 0,
        sourceY: 0,
        destinationX: 1,
        destinationY: 2,
        width: 512,
        height: 3
      },
      {
        tileX: 2,
        tileY: 2,
        sourceX: 0,
        sourceY: 0,
        destinationX: 513,
        destinationY: 2,
        width: 4,
        height: 3
      }
    ]);
  });

  it('treats right and bottom edges as exclusive and supports other tile sizes', () => {
    expect(getXyzTiles(1, 256, [256, 0, 256, 256])).toEqual([
      {
        tileX: 1,
        tileY: 0,
        sourceX: 0,
        sourceY: 0,
        destinationX: 0,
        destinationY: 0,
        width: 256,
        height: 256
      }
    ]);
    expect(getXyzTiles(0, 10, [1, 2, 3, 4])).toHaveLength(1);
    expect(() => getXyzTiles(1, 256, [256, 0, 257, 256])).toThrow('Invalid XYZ pixel window');
  });

  it('matches Python round(height * 4) / 4 on elevation edges and half steps', () => {
    // Expected heights from Python's round(height * 4) / 4. Every input is a Terrarium sample.
    const examples = [
      [-32768, -32768],
      [-0.375, -0.5],
      [-0.125, 0],
      [-31 / 256, 0],
      [31 / 256, 0],
      [0.125, 0],
      [33 / 256, 0.25],
      [0.375, 0.5],
      [0.625, 0.5],
      [4477.875, 4478],
      [32767 + 255 / 256, 32768]
    ];
    for (const [elevation, rounded] of examples) {
      expect(quantiseTerrariumElevation(elevation, 0.25)).toBe(rounded);
    }

    const image = {
      width: 4,
      height: 1,
      pixels: Uint8Array.of(
        128,
        0,
        32,
        255,
        128,
        0,
        96,
        255,
        127,
        255,
        160,
        255,
        255,
        255,
        255,
        255
      )
    };
    processTerrarium(image, {quantisation: 0.25});
    expect(image.pixels).toEqual(
      Uint8Array.of(128, 0, 0, 255, 128, 0, 128, 255, 127, 255, 128, 255, 0, 0, 0, 255)
    );
  });

  it('repairs spikes against the quantised 3×3 neighbourhood before masking water', () => {
    const elevations = [3000, 1, 1, 1, -1, -1, 1, -1, 1];
    const pixels = new Uint8Array(elevations.length * 4);
    elevations.forEach((elevation, index) => {
      const shifted = elevation + 32768;
      pixels.set([shifted >> 8, shifted & 255, 0, 255], index * 4);
    });
    processTerrarium(
      {width: 3, height: 3, pixels},
      {quantisation: 1, spikeThreshold: 500, water: {threshold: 0, noData: -9999}}
    );
    expect(
      elevations.map((_, index) =>
        decodeTerrariumElevation(pixels[index * 4], pixels[index * 4 + 1], pixels[index * 4 + 2])
      )
    ).toEqual([1, 1, 1, 1, -9999, -9999, 1, -9999, 1]);
  });
});

const mosaic: XyzMosaicRecipe = {
  kind: 'xyz-mosaic',
  provider: 'mapterhorn',
  zoom: 13,
  originPixel: [2186329, 1491401],
  width: 2048,
  height: 2048,
  quantisation: 0.25
};
const raster = {file: 'dem.png', width: 2048, height: 2048, encoding: 'terrarium'};

describe('showcase live manifest schema', () => {
  it('accepts legacy manifests, declarative mosaics, and module recipes for unlisted files', () => {
    expect(validateRemoteManifest({raster})).toEqual([]);
    expect(
      validateRemoteManifest({
        raster,
        remote: {
          'dem.png': mosaic,
          'validity.bin': {
            kind: 'module',
            providers: ['earth-search'],
            parameters: {scene: 'pinned'}
          }
        }
      })
    ).toEqual([]);
  });

  it('checks the recipe shape, provider, window, raster and quantisation', () => {
    expect(validateRemoteManifest({remote: []})).toHaveLength(1);
    expect(validateRemoteManifest({remote: {'a.bin': {kind: 'other'}}})).toHaveLength(1);
    expect(
      validateRemoteManifest({remote: {'a.bin': {kind: 'module', providers: ['toString']}}})
    ).toHaveLength(1);
    expect(
      validateRemoteManifest({remote: {'../a.bin': {kind: 'module', providers: ['earth-search']}}})
    ).toHaveLength(1);
    expect(
      validateRemoteManifest({
        raster,
        remote: {'dem.png': {...mosaic, provider: 'swissimage'}}
      })
    ).toHaveLength(1);
    expect(
      validateRemoteManifest({
        raster,
        remote: {'dem.png': {...mosaic, width: 0, quantisation: 0.1, originPixel: [1, -1]}}
      })
    ).toHaveLength(3);
  });

  it('requires the water sentinel to agree with the raster no-data value', () => {
    const water = {threshold: 0, noData: -9999};
    const remote = {'dem.png': {...mosaic, spikeThreshold: 500, water}};
    expect(validateRemoteManifest({raster, remote})).toHaveLength(1);
    expect(validateRemoteManifest({raster: {...raster, noData: -9999}, remote})).toEqual([]);
  });
});

it('routes a declared dataset file to its provider and surfaces failures without a fallback', async () => {
  const datasetId = 'remote-routing-test';
  const manifestUrl = getDataFileUrl(datasetId, 'manifest.json');
  const tileUrl = 'https://tiles.mapterhorn.com/0/0/0.webp';
  const fetch = vi.fn(async (url: string) => {
    if (url === manifestUrl) {
      return Response.json({
        id: datasetId,
        remote: {
          'dem.png': {...mosaic, zoom: 0, originPixel: [0, 0], width: 1, height: 1}
        }
      });
    }
    if (url === tileUrl) return new Response(null, {status: 503});
    return new Response(Uint8Array.of(123));
  });
  vi.stubGlobal('fetch', fetch);
  try {
    await expect(fetchBytes(getDataFileUrl(datasetId, 'dem.png'))).rejects.toThrow(
      `Mapterhorn ${tileUrl}: Error: HTTP 503`
    );
    const bundledUrl = getDataFileUrl(datasetId, 'metadata.bin');
    expect(new Uint8Array(await fetchBytes(bundledUrl))).toEqual(Uint8Array.of(123));
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([manifestUrl, tileUrl, bundledUrl]);
  } finally {
    vi.unstubAllGlobals();
  }
});

it('routes standalone oracle checks to the frozen spectral grid and bytes', async () => {
  const baseUrl = 'http://localhost:5313/atlas/';
  const manifestUrl = new URL('data/dixie-spectral/manifest.json', baseUrl);
  const binaryUrl = new URL('data/dixie-spectral/nir_before.bin', baseUrl);
  const page = {route: vi.fn()};
  await routeShowcaseFixtures(page, baseUrl, ['dixie-spectral']);

  const [[matches, handle]] = page.route.mock.calls;
  expect(matches(manifestUrl)).toBe(true);
  expect(matches(binaryUrl)).toBe(true);
  expect(matches(new URL('data/dixie-fire/dem.png', baseUrl))).toBe(false);
  expect(matches(new URL(manifestUrl.pathname, 'https://example.org'))).toBe(false);
  const fulfill = vi.fn();
  await handle({request: () => ({url: () => manifestUrl.href}), fulfill});
  const manifest = JSON.parse(fulfill.mock.calls[0][0].body);
  expect(manifest.raster).toMatchObject({width: 250, height: 250});
  expect(manifest).not.toHaveProperty('remote');
  fulfill.mockClear();
  await handle({request: () => ({url: () => binaryUrl.href}), fulfill});
  expect(fulfill.mock.calls[0][0]).toMatchObject({
    contentType: 'application/octet-stream',
    body: readFileSync(resolveShowcaseDataPath('dixie-spectral', 'nir_before.bin'))
  });
});

describe('showcase response validation', () => {
  function stubCache(initial?: Response) {
    let entry = initial;
    const cache = {
      match: vi.fn(async () => entry?.clone()),
      put: vi.fn(async (_key: string, response: Response) => {
        entry = response;
      }),
      delete: vi.fn(async () => {
        entry = undefined;
        return true;
      })
    };
    vi.stubGlobal('caches', {open: async () => cache});
    return cache;
  }

  it('evicts stale HTML and caches only matching STAC items', async () => {
    const html = '<!doctype html><title>Missing raster</title>';
    const item = {type: 'Feature', id: 'wanted', collection: 'pinned', assets: {}, properties: {}};
    const cache = stubCache(new Response(html));
    const request = vi
      .fn()
      .mockResolvedValueOnce(Response.json({...item, id: 'wrong'}))
      .mockResolvedValueOnce(Response.json(item));
    vi.stubGlobal('fetch', request);
    try {
      await expect(fetchStacItem('pinned', 'wanted')).rejects.toThrow('invalid STAC item');
      expect(cache.delete).toHaveBeenCalledOnce();
      expect(cache.put).not.toHaveBeenCalled();
      await expect(fetchStacItem('pinned', 'wanted')).resolves.toEqual(item);
      await expect(fetchStacItem('pinned', 'wanted')).resolves.toEqual(item);
      expect(request).toHaveBeenCalledTimes(2);
      expect(cache.put).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects a decoded XYZ tile with the wrong dimensions before caching it', async () => {
    const cache = stubCache();
    const request = vi.fn(async () => new Response(Uint8Array.of(1)));
    vi.stubGlobal('fetch', request);
    vi.stubGlobal('createImageBitmap', async () => ({width: 1, height: 1, close() {}}));
    vi.stubGlobal(
      'OffscreenCanvas',
      class {
        getContext() {
          return {drawImage() {}, getImageData: () => ({data: new Uint8ClampedArray(4)})};
        }
      }
    );
    try {
      await expect(fetchXyzMosaic(XYZ_PROVIDERS.mapterhorn, 0, [0, 0, 1, 1])).rejects.toThrow(
        'expected 512×512 pixels, got 1×1'
      );
      expect(cache.put).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects invalid gzip and incorrect decoded sizes before caching an asset', async () => {
    const recipe: ModuleRemoteRecipe = {kind: 'module', providers: ['earth-search']};
    const manifest: DatasetManifest = {
      id: 'dixie-fire',
      version: 1,
      kind: 'raster',
      bbox: [0, 0, 1, 1],
      displayDelivery: {revision: 2},
      raster: {file: 'band.bin', width: 2, height: 1, encoding: 'uint16-bin', bounds: [0, 0, 1, 1]}
    };
    const cache = stubCache();
    const valid = Uint8Array.of(3, 0, 4, 0);
    const request = vi
      .fn()
      .mockResolvedValueOnce(new Response('<!doctype html>'))
      .mockResolvedValueOnce(new Response(new Uint8Array(gzipSync(valid.subarray(0, 2)))))
      .mockResolvedValueOnce(new Response(new Uint8Array(gzipSync(valid))));
    vi.stubGlobal('fetch', request);
    const load = () =>
      loadDeliveredRaster('https://example.test/', {
        manifest,
        recipe,
        file: 'band.bin'
      });
    try {
      await expect(load()).rejects.toThrow('band.bin.gzip.bin');
      await expect(load()).rejects.toThrow('expected 4 decoded bytes, received 2');
      expect(cache.put).not.toHaveBeenCalled();
      await expect(load()).resolves.toEqual(valid.buffer);
      await expect(load()).resolves.toEqual(valid.buffer);
      expect(request).toHaveBeenCalledTimes(3);
      expect(cache.put).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('loads a Cloud Repair display mask from its prepared download', async () => {
    const file = 'pilbara-mask.png';
    const recipe: ModuleRemoteRecipe = {kind: 'module', providers: ['earth-search']};
    const manifest: DatasetManifest = {
      id: 'sentinel-cloud-repair',
      version: 2,
      kind: 'raster',
      bbox: [0, 0, 1, 1],
      displayDelivery: {revision: 1},
      rasters: {
        mask: {file, width: 1, height: 1, encoding: 'uint8-classes', bounds: [0, 0, 1, 1]}
      }
    };
    const pixels = Uint8Array.of(4, 4, 4, 255);
    const request = vi.fn(async (_url: string) => new Response(new Uint8Array(gzipSync(pixels))));
    vi.stubGlobal('location', new URL('https://example.test/'));
    vi.stubGlobal('fetch', request);
    try {
      await expect(loadRemoteFile(manifest, file, recipe)).resolves.toEqual({
        width: 1,
        height: 1,
        pixels
      });
      expect(request).toHaveBeenCalledOnce();
      expect(request.mock.calls[0]?.[0]).toBe(
        'https://example.test/showcase-display/sentinel-cloud-repair/v1/pilbara-mask.png.gzip.bin'
      );
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects redirects and invalid range lengths without caching them', async () => {
    const url = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/example.tif';
    const cache = stubCache();
    const range = {status: 206, headers: {'Content-Range': 'bytes 0-3/8'}};
    const request = vi
      .fn()
      .mockResolvedValueOnce(Response.redirect('https://example.test/elsewhere'))
      .mockResolvedValueOnce(new Response(Uint8Array.of(1), range))
      .mockResolvedValueOnce(new Response(Uint8Array.of(1, 2, 3, 4), range));
    vi.stubGlobal('fetch', request);
    const load = () => fetchCachedRange('Earth Search', url, 'bytes=0-3', undefined, true);
    try {
      await expect(load()).rejects.toThrow('HTTP 302');
      await expect(load()).rejects.toThrow('Invalid COG range response');
      expect(cache.put).not.toHaveBeenCalled();
      await expect(load()).resolves.toMatchObject({bytes: Uint8Array.of(1, 2, 3, 4).buffer});
      expect(request).toHaveBeenLastCalledWith(
        url,
        expect.objectContaining({redirect: 'error', headers: {Range: 'bytes=0-3'}})
      );
      expect(cache.put).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects a WorldCover asset outside its collection before requesting a SAS', async () => {
    const file = 'worldcover.png';
    const recipe: ModuleRemoteRecipe = {
      kind: 'module',
      providers: ['planetary-computer'],
      parameters: {item: 'pinned'}
    };
    const manifest: DatasetManifest = {
      id: 'dixie-fire',
      version: 1,
      kind: 'raster',
      bbox: [-122, 40, -121, 41],
      raster: {
        file,
        width: 1,
        height: 1,
        encoding: 'uint8-classes',
        bounds: [-122, 40, -121, 41],
        boundsProjected: [620000, 4410000, 620200, 4410200],
        cellSizeM: 200,
        projection: 'EPSG:32610'
      }
    };
    const request = vi.fn(async () =>
      Response.json({
        type: 'Feature',
        id: recipe.parameters?.['item'],
        collection: 'esa-worldcover',
        properties: {},
        assets: {
          map: {
            href: 'https://ai4edataeuwest.blob.core.windows.net/other-container/archive.tif',
            'proj:transform': [1, 0, -123, 0, -1, 42]
          }
        }
      })
    );
    vi.stubGlobal('fetch', request);
    try {
      await expect(rebuildDixieFire({manifest, file, recipe})).rejects.toThrow(
        'unexpected COG asset destination'
      );
      expect(request).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
