// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isRasterSampleValid, sampleRaster} from '@loaders.gl/core/loader-utils';
import {afterEach, beforeEach, expect, it, vi} from 'vitest';
import {
  readCogWindow,
  type CogWindow,
  type CogWindowOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog';
import {prepareCogRaster} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog-window-raster';
import {
  COG_FIXTURE_PROVIDER,
  COG_FIXTURE_URL,
  GDAL_OVERVIEW,
  GDAL_WINDOW,
  getCogFixtureResponse,
  LEGACY_PADDED_WINDOW
} from './cog-window-reference';

beforeEach(() => {
  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) => getCogFixtureResponse(options));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const readWindow = (window: CogWindow, options: Partial<CogWindowOptions> = {}) =>
  readCogWindow(COG_FIXTURE_URL, window, {provider: COG_FIXTURE_PROVIDER, ...options});

it('preserves GDAL samples, signed storage and requested band order at base resolution', async () => {
  const result = await readWindow([2, 1, 5, 4], {bands: [1, 0]});
  expect(result).toMatchObject({width: 3, height: 3, overview: 0, noData: -9999});
  expect(result.bands.map(band => Array.from(band))).toEqual(GDAL_WINDOW.values);
  expect(result.bands.every(band => band instanceof Int16Array)).toBe(true);
  expect(result.raster.bands?.map(band => band.index)).toEqual([1, 0]);
  expect(result.raster.transform).toEqual(GDAL_WINDOW.affine);
  const all = await readWindow([2, 1, 5, 4], {bands: []});
  expect(all.bands.map(band => Array.from(band))).toEqual([...GDAL_WINDOW.values].reverse());
});

it('addresses the complete odd overview and expands a fractional overview window', async () => {
  const full = await readWindow([0, 0, 5, 4], {bands: [1], overview: 1});
  expect(full).toMatchObject({width: 3, height: 2, overview: GDAL_OVERVIEW.level});
  expect(Array.from(full.bands[0])).toEqual(GDAL_OVERVIEW.band);

  // Full-resolution columns [2,4] become [1.2,2.4] in the 3-column IFD.
  const partial = await readWindow([2, 0, 4, 4], {bands: [1], overview: 1});
  expect(partial).toMatchObject({width: 2, height: 2, overview: 1});
  expect(Array.from(partial.bands[0])).toEqual([102, 104, 122, 124]);
  expect(partial.raster.transform?.[0]).toBeCloseTo(10 / 3, 12);
  expect(partial.raster.transform?.[2]).toBeCloseTo(500000 + 10 / 3, 9);
});

it('selects a reduced image only if both native axes align and contain the required samples', async () => {
  const options = {bands: [1], overview: 'auto', outputSize: [2, 2]} as const;
  const aligned = await readWindow([0, 0, 5, 4], options);
  expect(aligned.overview).toBe(1);
  expect(Array.from(aligned.bands[0])).toEqual([100, 104, 120, 124]);

  const unaligned = await readWindow([0, 0, 4, 4], options);
  expect(unaligned.overview).toBe(0);
  expect(Array.from(unaligned.bands[0])).toEqual([100, 102, 120, 122]);

  const unalignedRow = await readWindow([0, 1, 5, 4], {...options, outputSize: [2, 1]});
  expect(unalignedRow.overview).toBe(0);
  expect(Array.from(unalignedRow.bands[0])).toEqual([110, 113]);

  const explicitBase = await readWindow([0, 0, 5, 4], {...options, overview: 0});
  expect(explicitBase.overview).toBe(0);
  expect(Array.from(explicitBase.bands[0])).toEqual([100, 103, 120, 123]);

  const tooFewRows = await readWindow([0, 0, 5, 4], {...options, outputSize: [2, 3]});
  expect(tooFewRows.overview).toBe(0);

  const native = await readWindow([0, 0, 5, 4], {bands: [1], overview: 'auto'});
  expect(native).toMatchObject({width: 5, height: 4, overview: 0});
});

it('reads the exact tiled IFD and handles a populated and a sparse tile on the same nonzero row', async () => {
  useFixture('sparseTiles');
  const result = await readWindow([4, 0, 6, 1], {overview: 0});
  expect(result.overview).toBe(0);
  expect(Array.from(result.bands[0])).toEqual([14, 15]);
  const sparse = await readWindow([15, 1, 17, 2]);
  expect(Array.from(sparse.bands[0])).toEqual([41, 0]);
  expect([0, 1].map(column => isRasterSampleValid(sparse.raster, column, 0, 0))).toEqual([
    true,
    false
  ]);
});

it('reads an independently positioned PixelIsPoint overview in its own integer lattice', async () => {
  useFixture('shiftedPointTiles');
  const result = await readWindow([2, 0, 4, 2], {overview: 1});
  expect(result.overview).toBe(1);
  expect(Array.from(result.bands[0])).toEqual([111]);
  expect(result.raster.transform).toEqual([2, 0, 3, 0, -2, 11]);
});

it('pins an explicit strip IFD independently of the public region tolerance', async () => {
  useFixture('closeStrips');
  const base = await readWindow([4, 0, 6, 1], {overview: 0});
  expect(base.overview).toBe(0);
  expect(Array.from(base.bands[0])).toEqual([14, 15]);
  const reduced = await readWindow([4, 0, 6, 1], {overview: 1});
  expect(reduced.overview).toBe(1);
  expect(Array.from(reduced.bands[0])).toEqual([113, 114, 115]);
});

it('inherits primary calibration in a stripped overview and honors a per-field override', async () => {
  useFixture('nonDyadicCalibration');
  const primary = await readWindow([0, 0, 12, 6]);
  expect(primary.raster.bands?.[0]).toMatchObject({dtype: 'uint16', scale: 0.01, offset: -2});
  for (const [overview, scale, physical] of [
    [1, 0.01, -1],
    [2, 0.02, 0]
  ]) {
    const result = await readWindow([0, 0, 12, 6], {overview});
    expect(result.bands[0]).toBeInstanceOf(Uint8Array);
    expect(result.bands[0][0]).toBe(100);
    expect(result.raster.bands?.[0]).toMatchObject({dtype: 'uint8', scale, offset: -2});
    expect(sampleRaster(result.raster, [0, 0], {domain: 'physical'}).values).toEqual([physical]);
  }
});

it('ignores unflagged TIFF pages when an automatic window is all padding', async () => {
  useFixture('unflaggedPage');
  const outside = await readWindow([-8, -4, 0, 0], {
    overview: 'auto',
    outputSize: [2, 1],
    fillValue: 42
  });
  expect(outside.overview).toBe(0);
  expect(Array.from(outside.bands[0])).toEqual([42, 42]);

  const unreferenced = await readWindow([1, 0, 2, 1]);
  expect(Array.from(unreferenced.bands[0])).toEqual([1]);
  expect(unreferenced.raster.crs).toBeUndefined();
  expect(unreferenced.raster.transform).toBeUndefined();
});

it('reads rotated and genuinely packed 15-bit TIFFs through the pixel source', async () => {
  useFixture('rotated');
  const rotated = await readWindow([1, 0, 2, 1]);
  expect(Array.from(rotated.bands[0])).toEqual([29]);
  expect(rotated.raster.transform).toEqual([2, 0.25, 2, 0.5, -2, 10.5]);

  useFixture('packed');
  const packed = await readWindow([0, 0, 4, 1]);
  expect(packed.bands[0]).toBeInstanceOf(Uint16Array);
  expect(Array.from(packed.bands[0])).toEqual([5, 12345, 32766, 7]);
});

it('applies declared alpha to red with and without returning the alpha plane', async () => {
  useFixture('alpha');
  const red = await readWindow([0, 0, 2, 1], {bands: [0]});
  const rgba = await readWindow([0, 0, 2, 1]);
  expect(red.bands).toHaveLength(1);
  expect(rgba.bands).toHaveLength(4);
  for (const result of [red, rgba]) {
    expect(Array.from(result.bands[0])).toEqual([42, 99]);
    expect([0, 1].map(column => isRasterSampleValid(result.raster, column, 0, 0))).toEqual([
      false,
      true
    ]);
  }
});

it('keeps an interpolated value valid when it equals the source nodata sentinel', async () => {
  useFixture('sentinelCollision');
  const result = await readWindow([0, 0, 2, 1], {outputSize: [4, 1], resampleMethod: 'bilinear'});
  expect(result.noData).toBe(0);
  expect(Array.from(result.bands[0])).toEqual([-2, 0, 2, 2]);
  expect(isRasterSampleValid(result.raster, 1, 0, 0)).toBe(true);
});

it('verifies a short initial range at EOF when Content-Range is hidden', async () => {
  const transport = vi.fn((_url: string, options?: RequestInit) =>
    getCogFixtureResponse(options, 'area', true)
  );
  vi.stubGlobal('fetch', transport);
  const result = await readWindow([0, 0, 1, 1], {bands: [1]});
  expect(Array.from(result.bands[0])).toEqual([100]);
  expect(transport.mock.results.some(result => result.value.status === 416)).toBe(true);
});

it('observes a queued cancellation after decoded samples enter the resize', async () => {
  const controller = new AbortController();
  const reason = new Error('stop RGB resize');
  const size = 128;
  const window = [0, 0, size, size] as const;
  const native = {
    width: size,
    height: size,
    bandCount: 1,
    dtype: 'uint8',
    data: new Uint8Array(size * size)
  } as const;
  const timer = setTimeout(() => controller.abort(reason), 0);
  try {
    await expect(
      prepareCogRaster(
        native,
        {
          index: 0,
          width: size,
          height: size,
          reduced: false,
          window,
          clippedWindow: window,
          nativeGrid: {baseSize: [size, size], scale: [1, 1], fractionalWindow: window, window}
        },
        [0],
        native,
        size * 2,
        size,
        {
          signal: controller.signal,
          resampleMethod: 'bilinear'
        }
      )
    ).rejects.toBe(reason);
  } finally {
    clearTimeout(timer);
  }
});

it('fills negative edges before resampling and publishes an invalid mask for padding', async () => {
  const padded = await readWindow([-1, -1, 4, 2], {bands: [1, 0], fillValue: 77});
  expect(padded.bands.map(band => Array.from(band))).toEqual(LEGACY_PADDED_WINDOW.values);
  expect(padded.raster.validityMasks?.map(mask => Array.from(mask.data))).toEqual(
    LEGACY_PADDED_WINDOW.validity
  );
  const empty = await readWindow([-4, -4, -2, -2], {bands: [0]});
  expect(Array.from(empty.bands[0])).toEqual([-9999, -9999, -9999, -9999]);
  expect(Array.from(empty.raster.validityMasks![0].data)).toEqual([0, 0, 0, 0]);

  const nearest = await readWindow([-1, 0, 3, 1], {
    bands: [1],
    fillValue: 80,
    outputSize: [3, 1]
  });
  expect(Array.from(nearest.bands[0])).toEqual([80, 100, 102]);

  const bilinear = await readWindow([0, -1, 2, 1], {
    bands: [1],
    fillValue: 80,
    outputSize: [3, 4],
    resampleMethod: 'bilinear'
  });
  expect(Array.from(bilinear.bands[0])).toEqual([
    80, 80, 80, 90, 90, 90, 100, 100, 101, 100, 100, 101
  ]);
  expect(Array.from(bilinear.raster.validityMasks![0].data)).toEqual([
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1
  ]);
});

it('reuses provider range entries across signed display URLs', async () => {
  const cache = new Map<string, Response>();
  vi.stubGlobal('caches', {
    open: async () => ({
      match: async (key: string) => cache.get(key)?.clone(),
      put: async (key: string, response: Response) => {
        cache.set(key, response);
      }
    })
  });
  const transport = vi.fn((url: string, options?: RequestInit) => {
    expect(url).toBe(`${COG_FIXTURE_URL}?sig=first`);
    return getCogFixtureResponse(options);
  });
  vi.stubGlobal('fetch', transport);
  const options = {provider: COG_FIXTURE_PROVIDER, displayCache: true, bands: [1]};
  const first = await readCogWindow(`${COG_FIXTURE_URL}?sig=first`, [0, 0, 1, 1], options);
  const requests = transport.mock.calls.length;
  expect(requests).toBeGreaterThan(0);
  const second = await readCogWindow(`${COG_FIXTURE_URL}?sig=second`, [0, 0, 1, 1], options);
  expect(second.bands).toEqual(first.bands);
  expect(transport).toHaveBeenCalledTimes(requests);
  for (const key of cache.keys()) {
    expect(new URL(key).searchParams.has('sig')).toBe(false);
    expect(new URL(key).searchParams.has('__showcase_byte_range')).toBe(true);
  }
});

it('forwards abort to active transport, preserves its reason and permits a retry', async () => {
  const controller = new AbortController();
  const reason = new Error('stop COG read');
  let requestSignal: AbortSignal | null | undefined;
  const {promise: started, resolve: startTransport} = createSignal();
  const {promise: aborted, resolve: abortTransport} = createSignal();
  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) => {
    requestSignal = options?.signal;
    startTransport();
    return new Promise<Response>((_resolve, reject) => {
      requestSignal?.addEventListener(
        'abort',
        () => {
          abortTransport();
          reject(requestSignal?.reason);
        },
        {once: true}
      );
    });
  });
  const reading = readWindow([0, 0, 1, 1], {signal: controller.signal});
  await started;
  controller.abort(reason);
  await expect(reading).rejects.toBe(reason);
  await aborted;
  expect(requestSignal?.aborted).toBe(true);

  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) => getCogFixtureResponse(options));
  const retried = await readWindow([0, 0, 1, 1], {bands: [1]});
  expect(Array.from(retried.bands[0])).toEqual([100]);
});

it('reports invalid window, output size, overview and band requests through the provider', async () => {
  await expect(readWindow([0, 0, 0, 1])).rejects.toThrow('invalid COG pixel window');
  await expect(readWindow([0, 0, 1, 1], {outputSize: [0, 1]})).rejects.toThrow('output size');
  await expect(readWindow([0, 0, 1, 1], {overview: -1})).rejects.toThrow('invalid overview index');
  await expect(readWindow([0, 0, 1, 1], {overview: 2})).rejects.toThrow('overview 2');
  await expect(readWindow([0, 0, 1, 1], {bands: [2]})).rejects.toThrow('indexes below 2');
  await expect(readWindow([-16000001, 0, 0, 1])).rejects.toThrow('16000000 cells');
});

it('keeps signed query credentials out of provider failures', async () => {
  vi.stubGlobal('fetch', () => new Response(null, {status: 403}));
  const reading = readCogWindow(`${COG_FIXTURE_URL}?sig=secret`, [0, 0, 1, 1], {
    provider: COG_FIXTURE_PROVIDER
  });
  await expect(reading).rejects.toThrow(`${COG_FIXTURE_PROVIDER} ${COG_FIXTURE_URL}`);
  await expect(reading).rejects.not.toThrow('secret');
});

function createSignal(): {promise: Promise<void>; resolve: () => void} {
  let resolve!: () => void;
  const promise = new Promise<void>(finish => {
    resolve = finish;
  });
  return {promise, resolve};
}

function useFixture(fixtureName: Parameters<typeof getCogFixtureResponse>[1]): void {
  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) =>
    getCogFixtureResponse(options, fixtureName)
  );
}
