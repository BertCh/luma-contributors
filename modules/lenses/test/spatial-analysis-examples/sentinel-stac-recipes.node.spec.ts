// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it, vi} from 'vitest';
import showcasePackage from '../../../../examples/deck/spatial-analysis-showcase/package.json';
import type {
  DatasetManifest,
  ModuleRemoteRecipe
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import {loadRemoteFile} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes/index';
import recording from './sentinel-stac-recording.json';
import {
  SENTINEL_REPLAY_GRID,
  SENTINEL_REPLAY_QUERY,
  SENTINEL_REPLAY_ROOT,
  SENTINEL_REPLAY_SEARCH
} from './sentinel-stac-reference';

afterEach(() => {
  vi.unstubAllGlobals();
});

it('declares all loaders.gl runtime packages used by the showcase directly', () => {
  expect(showcasePackage.dependencies).toMatchObject({
    '@loaders.gl/core': '5.0.7',
    '@loaders.gl/ogc': '5.0.7',
    '@loaders.gl/pointclouds': '5.0.7',
    '@loaders.gl/raster': '5.0.7',
    '@loaders.gl/tables': '5.0.7'
  });
});

it('encodes calibrated NDVI through the showcase display recipe', async () => {
  const [newer, older] = recording.expectedSelection;
  stubRecipeSources();
  const {manifest, recipe} = getRecipeManifest('ndvi-timeseries', 'ndvi.bin', [newer.id, older.id]);
  const result = await loadRemoteFile(manifest, 'ndvi.bin', recipe, undefined, {extent: 'display'});
  if (!(result instanceof ArrayBuffer)) throw new Error('Expected a binary NDVI stack');
  // The new scene gives ±2/3 and the uncalibrated scene gives ∓1/2. The last cell lacks support.
  expect(Array.from(new Uint8Array(result))).toEqual([212, 42, 128, 0, 64, 191, 128, 0]);
});

it('uses independently calibrated NIR and SWIR in the regional Dixie display recipe', async () => {
  const [newer, older] = recording.expectedSelection;
  stubRecipeSources();
  const file = 'regional-dnbr.bin';
  const {manifest, recipe} = getRecipeManifest('dixie-spectral', file, [older.id, newer.id]);
  const result = await loadRemoteFile(manifest, file, recipe, undefined, {extent: 'display'});
  if (!(result instanceof ArrayBuffer)) throw new Error('Expected a binary dNBR raster');
  const change = new Float32Array(result);
  expect(change).toHaveLength(4);
  // The before ratios are [-1/2, 1/2, 0]. The calibrated after ratios are [0, -6/7, -5/12].
  expect(change[0]).toBeCloseTo(-0.5, 6);
  expect(change[1]).toBeCloseTo(19 / 14, 6);
  expect(change[2]).toBeCloseTo(5 / 12, 6);
  expect(change[3]).toBeNaN();
});

function getRecipeManifest(id: string, file: string, sceneIds: string[]) {
  const {bounds, width, height, cellSize} = SENTINEL_REPLAY_GRID;
  const recipe: ModuleRemoteRecipe = {
    kind: 'module',
    providers: ['earth-search'],
    parameters: {
      regional: true,
      searchDisplayItems: true,
      displayItems: Object.fromEntries(sceneIds.map(scene => [scene, [scene]]))
    }
  };
  const manifest: DatasetManifest = {
    id,
    version: 1,
    kind: 'raster',
    bbox: [...SENTINEL_REPLAY_QUERY.bbox],
    raster: {
      file,
      encoding: id === 'ndvi-timeseries' ? 'uint8-bin' : 'float32-bin',
      width,
      height,
      depth: sceneIds.length,
      bounds: [...SENTINEL_REPLAY_QUERY.bbox],
      boundsProjected: bounds,
      cellSizeM: cellSize,
      projection: 'EPSG:32610'
    },
    properties: {scenes: sceneIds.map(scene => ({scene}))},
    remote: {[file]: recipe}
  };
  return {manifest, recipe};
}

function stubRecipeSources(): void {
  const highFirst = Uint8Array.from(atob(recording.syntheticTiffs.highFirst), character =>
    character.charCodeAt(0)
  );
  const lowFirst = Uint8Array.from(atob(recording.syntheticTiffs.lowFirst), character =>
    character.charCodeAt(0)
  );
  // Both fixture TIFFs end with one six-sample uint16 strip. Replace its samples with SCL class 4.
  const classes = lowFirst.slice();
  const strip = new DataView(classes.buffer, classes.length - 6 * Uint16Array.BYTES_PER_ELEMENT);
  for (let sample = 0; sample < 6; sample++) {
    strip.setUint16(sample * Uint16Array.BYTES_PER_ELEMENT, 4, true);
  }
  const sources = new Map<string, Uint8Array<ArrayBuffer>>();
  const items = recording.pages.map(({features: [item]}, index) => {
    const red = item.assets.red.href;
    const nir = item.assets.nir.href;
    const swir = red.replace(/B04\.tif$/, 'B12.tif');
    const scl = red.replace(/B04\.tif$/, 'SCL.tif');
    sources.set(red, index === 0 ? lowFirst : highFirst);
    sources.set(nir, index === 0 ? highFirst : lowFirst);
    sources.set(swir, index === 0 ? lowFirst : highFirst);
    sources.set(scl, classes);
    const calibration = index === 0 ? {'raster:bands': [{scale: 0.0001, offset: -0.05}]} : {};
    const shortwaveCalibration =
      index === 0 ? {'raster:bands': [{scale: 0.0002, offset: 0.05}]} : {};
    return {
      ...item,
      properties: {
        ...item.properties,
        'proj:shape': [2, 3],
        'proj:transform': item.assets.red['proj:transform']
      },
      assets: {
        red: {href: red, ...calibration},
        nir: {href: nir, ...calibration},
        swir22: {href: swir, ...shortwaveCalibration},
        scl: {href: scl}
      }
    };
  });

  vi.stubGlobal('caches', undefined);
  vi.stubGlobal('fetch', async (href: string, options?: RequestInit) => {
    const destination = new URL(href);
    if (href === SENTINEL_REPLAY_ROOT) return Response.json(recording.root);
    if (`${destination.origin}${destination.pathname}` === SENTINEL_REPLAY_SEARCH) {
      const item = items.find(candidate => candidate.id === destination.searchParams.get('ids'));
      if (!item) throw new Error(`Unexpected scene query ${href}`);
      return Response.json({type: 'FeatureCollection', features: [item], links: []});
    }
    const source = sources.get(href);
    const range = /^bytes=(\d+)-(\d+)$/.exec(new Headers(options?.headers).get('Range') ?? '');
    if (!source || !range) throw new Error(`Unexpected COG request ${href}`);
    const start = Number(range[1]);
    const end = Math.min(Number(range[2]), source.length - 1);
    if (start >= source.length) {
      return new Response(null, {
        status: 416,
        headers: {'Content-Range': `bytes */${source.length}`}
      });
    }
    const body = source.slice(start, end + 1);
    return new Response(body, {
      status: 206,
      headers: {
        'Content-Type': 'image/tiff',
        'Content-Range': `bytes ${start}-${end}/${source.length}`,
        'Content-Length': String(body.length)
      }
    });
  });
}
