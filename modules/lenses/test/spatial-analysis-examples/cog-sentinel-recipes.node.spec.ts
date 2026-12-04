// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, it, vi} from 'vitest';
import type {DatasetManifest} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import {EARTH_SEARCH} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/providers';
import rebuildNdvi from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes/ndvi-timeseries';
import {
  readSentinelWindow,
  sampleSentinelClasses,
  SENTINEL_COLLECTION
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import type {StacAsset} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/stac';
import {getCogFixtureResponse} from './cog-window-reference';

const ACQUISITION = 'S2B_10TFK_20210713_0_L2A';
const COG_ROOT =
  'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/FK/2021/7/' +
  ACQUISITION;
const STAC_URL = `${EARTH_SEARCH.baseUrl}/collections/${SENTINEL_COLLECTION}/items/${ACQUISITION}`;
const SOURCE_TRANSFORM = [10, 0, 600000, 0, -10, 4500000];

afterEach(() => {
  vi.unstubAllGlobals();
});

it('keeps masked reflectance and clear classes out of the production NDVI recipe', async () => {
  const red = asset('B04', [2, 4], '666');
  const nir = asset('B08', [2, 4]);
  const scl = asset('SCL', [2, 4]);
  const fixtures = new Map([
    [red.href, 'maskedRecipeRed'],
    [nir.href, 'maskedRecipeNir'],
    [scl.href, 'maskedRecipeScl']
  ] as const);
  vi.stubGlobal('fetch', (url: string, options?: RequestInit) => {
    if (url === STAC_URL) {
      return Response.json({
        type: 'Feature',
        id: ACQUISITION,
        collection: SENTINEL_COLLECTION,
        properties: {},
        assets: {red, nir, scl}
      });
    }
    const fixture = fixtures.get(url);
    if (!fixture) throw new Error(`Unexpected Sentinel fixture URL ${url}`);
    return getCogFixtureResponse(options, fixture);
  });
  const manifest: DatasetManifest = {
    id: 'fixture-ndvi',
    version: 1,
    kind: 'raster',
    bbox: [-121, 40, -120.9, 40.1],
    raster: {
      file: 'ndvi.bin',
      encoding: 'uint8-bin',
      width: 2,
      height: 1,
      depth: 1,
      bounds: [-121, 40, -120.9, 40.1],
      projection: 'EPSG:32610',
      boundsProjected: [600000, 4499980, 600040, 4500000],
      cellSizeM: 20
    },
    properties: {scenes: [{scene: ACQUISITION, date: '2021-07-13'}]}
  };
  const data = await rebuildNdvi({
    manifest,
    file: 'ndvi.bin',
    recipe: {kind: 'module', providers: ['earth-search']},
    extent: 'test'
  });
  if (!(data instanceof ArrayBuffer)) throw new Error('Expected binary NDVI output');
  // The first cell keeps raw red 100 and NIR 300. The second has masked SCL 4.
  expect(Array.from(new Uint8Array(data))).toEqual([191, 0]);
});

it('samples a non-dyadic Sentinel overview at a nonzero window origin', async () => {
  const source = asset('SCL', [6, 12]);
  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) =>
    getCogFixtureResponse(options, 'nonDyadicCalibration')
  );
  const grid = {
    bounds: [600040, 4499960, 600100, 4499990] as [number, number, number, number],
    width: 2,
    height: 1,
    cellSize: 30
  };
  const result = await readSentinelWindow(source, grid, undefined, 1, true);
  expect(result.stride).toBe(3);
  expect(result.left).toBeCloseTo(1 / 3, 12);
  expect(result.top).toBeCloseTo(1 / 3, 12);
  expect(result.stepX).toBe(1);
  expect(result.stepY).toBe(1);
  expect(result.raster.transform).toEqual([30, 0, 600030, 0, -30, 4500000]);
  expect(Array.from(sampleSentinelClasses(result, grid))).toEqual([20, 30]);
});

function asset(band: string, shape: [number, number], nodata?: string): StacAsset {
  return {
    href: `${COG_ROOT}/${band}.tif`,
    'proj:transform': SOURCE_TRANSFORM,
    'proj:shape': shape,
    'raster:bands': [{nodata}]
  };
}
