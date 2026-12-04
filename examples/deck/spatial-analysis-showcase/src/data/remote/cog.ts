// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  NumericRasterData,
  RasterSourceMetadata,
  TypedArray
} from '@loaders.gl/core/loader-utils';
import type {TiffSourceDecoder} from '@loaders.gl/raster/geotiff/lib/tiff/tiff-source-decoder';
import {
  getCogWindowPlan,
  getNativeTileLevels,
  readCogTiles,
  type CogWindowPlan
} from './cog-native-window';
import {describeCogPixels, readCogPixels} from './cog-pixel-window';
import {getCogBands, prepareCogRaster} from './cog-window-raster';
import {fetchCachedRange} from './fetch-cache';
import {EARTH_SEARCH, PLANETARY_COMPUTER} from './providers';

// Match the loaders.gl region source's default decoded-cell budget.
const MAXIMUM_COG_WINDOW_CELL_COUNT = 16_000_000;

/** Half-open window in full-resolution source pixels (negative edges may be filled). */
export type CogWindow = readonly [left: number, top: number, right: number, bottom: number];

export type CogWindowOptions = {
  provider: string;
  signal?: AbortSignal;
  /** Zero-based band indexes in the desired output order. Omit or pass [] for all bands. */
  bands?: readonly number[];
  /**
   * TIFF image index including 0 for full resolution (the default).
   * 'auto' chooses the smallest aligned overview at least as large as the requested output.
   */
  overview?: number | 'auto';
  /** Output dimensions. Omit to return the selected image's native pixels. */
  outputSize?: readonly [width: number, height: number];
  resampleMethod?: 'nearest' | 'bilinear';
  fillValue?: number;
  /** Retain compressed ranges in the showcase's provider Cache API. */
  displayCache?: boolean;
  /** Check the selected image's original grid before any clipping, fill or resampling. */
  validateSource?: (metadata: RasterSourceMetadata) => void;
};

export type CogWindowResult = {
  width: number;
  height: number;
  bands: TypedArray[];
  noData: number | null;
  overview: number;
  /** Placement of the native window before any output resize. */
  nativeGrid: CogNativeGrid;
  /** The same samples, with affine, ordered band metadata and validity for resident upload. */
  raster: NumericRasterData;
};

export type CogNativeGrid = {
  baseSize: readonly [width: number, height: number];
  scale: readonly [columnScale: number, rowScale: number];
  fractionalWindow: CogWindow;
  window: CogWindow;
};

/** Reads a native COG window through loaders.gl, then applies showcase fill and resizing. */
export async function readCogWindow(
  input: string | Blob,
  window: CogWindow,
  options: CogWindowOptions
): Promise<CogWindowResult> {
  const {
    provider,
    signal,
    displayCache = false,
    fillValue,
    resampleMethod,
    validateSource
  } = options;
  const outputSize = options.outputSize && ([...options.outputSize] as const);
  const overview = options.overview ?? 0;
  const bands = options.bands && [...options.bands];
  const requestedWindow = [...window] as const;
  const url = typeof input === 'string' ? input : undefined;
  const displayUrl = url === undefined ? undefined : new URL(url);
  // The original signed URL stays with transport. Diagnostics and Cache API keys omit its token.
  if (displayUrl?.searchParams.has('sig')) displayUrl.search = '';
  signal?.throwIfAborted();
  try {
    if (
      requestedWindow.length !== 4 ||
      !requestedWindow.every(Number.isSafeInteger) ||
      !Number.isSafeInteger(requestedWindow[2] - requestedWindow[0]) ||
      !Number.isSafeInteger(requestedWindow[3] - requestedWindow[1]) ||
      requestedWindow[2] <= requestedWindow[0] ||
      requestedWindow[3] <= requestedWindow[1] ||
      (outputSize &&
        (outputSize.length !== 2 ||
          !outputSize.every(value => Number.isSafeInteger(value) && value > 0)))
    ) {
      throw new Error(`invalid COG pixel window [${requestedWindow}] or output size`);
    }
    if (overview !== 'auto' && (!Number.isSafeInteger(overview) || overview < 0))
      throw new Error('invalid overview index');

    const {createGeoTIFFSource} = await import('@loaders.gl/raster/geotiff/api');
    signal?.throwIfAborted();
    const credit = [EARTH_SEARCH, PLANETARY_COMPUTER].find(entry => entry.name === provider);
    const transport =
      url === undefined ? undefined : createCogRangeTransport(provider, url, displayCache);
    const source = createGeoTIFFSource(
      input,
      transport
        ? {
            core: {
              attributions: credit && [credit.attribution],
              fetch: async (_requestUrl: string, request?: RequestInit) => {
                const range = new Headers(request?.headers).get('Range');
                if (!range) throw new Error('Expected a single COG byte range');
                const {bytes, headers} = await transport.read(range, request?.signal ?? signal);
                return new Response(bytes, {status: 206, headers});
              }
            }
          }
        : {}
    );
    let decoder: TiffSourceDecoder | undefined;
    try {
      let metadata: RasterSourceMetadata | undefined;
      try {
        metadata = await source.getMetadata({signal});
      } catch (error) {
        signal?.throwIfAborted();
        // The pixel decoder retains packed sample representations excluded from region metadata.
        if (
          !(error instanceof Error) ||
          !error.message.startsWith('GeoTIFFRasterSource does not support sample format')
        )
          throw error;
      }
      const levels = metadata ? getNativeTileLevels(metadata) : [];
      const native =
        metadata &&
        levels[0]?.index === 0 &&
        (overview === 'auto'
          ? !outputSize || levels.length === metadata.overviews?.length
          : levels.some(level => level.index === overview));
      if (native && metadata) {
        return await readWindow(
          metadata,
          getCogWindowPlan(levels, requestedWindow, overview, outputSize),
          (plan, selection) => readCogTiles(source, metadata!, plan, selection, signal)
        );
      }

      const {openGeoTIFFSourceDecoder} = await import(
        '@loaders.gl/raster/geotiff/lib/tiff/geotiff-source-adapter'
      );
      decoder = await openGeoTIFFSourceDecoder(
        typeof input === 'string'
          ? {
              fetch: (slices, requestSignal) =>
                Promise.all(
                  slices.map(async ({offset, length}) => {
                    const result = await transport!.read(
                      `bytes=${offset}-${offset + length - 1}`,
                      requestSignal ?? signal
                    );
                    return result.bytes;
                  })
                ),
              get fileSize() {
                return transport!.fileSize;
              },
              close: () => {}
            }
          : input,
        signal
      );
      const pixels = await describeCogPixels(decoder, signal, metadata);
      const plan = getCogWindowPlan(pixels.levels, requestedWindow, overview, outputSize);
      const levelMetadata = pixels.getMetadata(plan.index);
      const registration =
        pixels.images[plan.index].getGeoKeys()?.['GTRasterTypeGeoKey'] ??
        pixels.images[0].getGeoKeys()?.['GTRasterTypeGeoKey'];
      const pixelRegistration =
        registration === 2
          ? 'point'
          : registration === 1
            ? 'area'
            : levelMetadata.pixelRegistration;
      return await readWindow({...levelMetadata, pixelRegistration}, plan, (window, selection) =>
        readCogPixels(pixels.images, levelMetadata, window, selection, signal)
      );
    } finally {
      source.finalize();
      await decoder?.close();
    }

    async function readWindow(
      metadata: RasterSourceMetadata,
      plan: CogWindowPlan,
      read: (plan: CogWindowPlan, selection: number[]) => Promise<NumericRasterData>
    ): Promise<CogWindowResult> {
      signal?.throwIfAborted();
      validateSource?.({
        ...metadata,
        width: plan.width,
        height: plan.height,
        transform: plan.transform
      });
      const selectedBands = bands?.length
        ? bands
        : Array.from({length: metadata.bandCount}, (_, index) => index);
      if (
        selectedBands.some(
          band => !Number.isSafeInteger(band) || band < 0 || band >= metadata.bandCount
        )
      )
        throw new Error(`bands must contain zero-based indexes below ${metadata.bandCount}`);
      const width = outputSize?.[0] ?? plan.window[2] - plan.window[0];
      const height = outputSize?.[1] ?? plan.window[3] - plan.window[1];
      validateCogSize(plan, width, height);
      const auxiliary =
        metadata.bands?.flatMap(band =>
          band.colorInterpretation === 'alpha' && !selectedBands.includes(band.index)
            ? [band.index]
            : []
        ) ?? [];
      const native = plan.clippedWindow
        ? await read(plan, [...selectedBands, ...auxiliary])
        : undefined;
      const raster = await prepareCogRaster(metadata, plan, selectedBands, native, width, height, {
        fillValue,
        resampleMethod,
        signal
      });
      return {
        width,
        height,
        bands: getCogBands(raster),
        noData: metadata.noData ?? null,
        overview: plan.index,
        raster,
        nativeGrid: plan.nativeGrid
      };
    }
  } catch (error) {
    signal?.throwIfAborted();
    const message = error instanceof Error ? error.message : String(error);
    const safeMessage = url && displayUrl ? message.replaceAll(url, displayUrl.href) : message;
    throw new Error(`${provider} ${displayUrl ?? 'COG Blob'}: ${safeMessage}`, {
      cause: error
    });
  }
}

function validateCogSize(plan: CogWindowPlan, width: number, height: number): void {
  const nativeWidth = plan.window[2] - plan.window[0];
  const nativeHeight = plan.window[3] - plan.window[1];
  if (
    width <= 0 ||
    height <= 0 ||
    width * height > MAXIMUM_COG_WINDOW_CELL_COUNT ||
    nativeWidth <= 0 ||
    nativeHeight <= 0 ||
    nativeWidth * nativeHeight > MAXIMUM_COG_WINDOW_CELL_COUNT
  ) {
    throw new Error(
      `outputSize and native window must each contain 1 to ${MAXIMUM_COG_WINDOW_CELL_COUNT} cells`
    );
  }
}

/** Validate a hidden Content-Range at EOF with a one-byte unsatisfiable range. */
function createCogRangeTransport(provider: string, url: string, useCache: boolean) {
  let fileSize: number | null = null;
  return {
    get fileSize() {
      return fileSize;
    },
    async read(range: string, signal?: AbortSignal) {
      const interval = /^bytes=(\d+)-(\d+)$/.exec(range);
      const start = Number(interval?.[1]);
      const end = Number(interval?.[2]);
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start)
        throw new Error('Expected a valid single COG byte range');
      const {bytes, headers} = await fetchCachedRange(provider, url, range, signal, useCache);
      const contentRange = headers.get('Content-Range');
      const actualEnd = start + bytes.byteLength - 1;
      const declaredSize =
        contentRange && Number(contentRange.slice(contentRange.lastIndexOf('/') + 1));
      if (declaredSize) {
        if (fileSize !== null && fileSize !== declaredSize)
          throw new Error('Remote COG length changed');
        fileSize = declaredSize;
      } else if (actualEnd < end && fileSize === null) {
        const candidateSize = actualEnd + 1;
        if (Number(headers.get('Content-Length')) !== bytes.byteLength)
          throw new Error('Short COG response requires Content-Length to verify EOF');
        const probe = await fetch(url, {
          headers: {Range: `bytes=${candidateSize}-${candidateSize}`},
          signal,
          redirect: 'error'
        });
        const unsatisfied = probe.headers.get('Content-Range');
        await probe.body?.cancel().catch(() => {});
        signal?.throwIfAborted();
        if (probe.status !== 416 || (unsatisfied && unsatisfied !== `bytes */${candidateSize}`))
          throw new Error('Could not verify EOF for a short COG range');
        if (fileSize !== null && fileSize !== candidateSize)
          throw new Error('Remote COG length changed');
        fileSize = candidateSize;
      }
      if (fileSize !== null && actualEnd !== Math.min(end, fileSize - 1))
        throw new Error('Invalid COG range for known file length');
      if (!contentRange && fileSize !== null) {
        const exposedHeaders = new Headers(headers);
        exposedHeaders.set('Content-Range', `bytes ${start}-${actualEnd}/${fileSize}`);
        return {bytes, headers: exposedHeaders};
      }
      return {bytes, headers};
    }
  };
}
