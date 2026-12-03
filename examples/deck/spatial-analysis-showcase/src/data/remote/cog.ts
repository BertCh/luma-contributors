// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {BlockedSourceOptions, Pool, RemoteSourceOptions, TypedArray} from 'geotiff';
import {fetchCachedRange} from './fetch-cache';

// GeoTIFF.js forwards block source options even though fromUrl only declares RemoteSourceOptions.
const COG_RANGE_OPTIONS: RemoteSourceOptions & BlockedSourceOptions = {blockSize: 65536};
const DISPLAY_COG_RANGE_OPTIONS: RemoteSourceOptions & BlockedSourceOptions = {
  ...COG_RANGE_OPTIONS,
  cacheSize: 256
};
let decoderPool: Pool | undefined;

/** Half-open window in full-resolution source pixels (negative edges may be filled). */
export type CogWindow = readonly [left: number, top: number, right: number, bottom: number];

export type CogWindowOptions = {
  provider: string;
  signal?: AbortSignal;
  /** Zero-based band indexes in the desired output order. Defaults to all bands. */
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
  /** Use the shared browser decoder pool and retain compressed ranges in the Cache API. */
  displayCache?: boolean;
};

export type CogWindowResult = {
  width: number;
  height: number;
  bands: TypedArray[];
  noData: number | null;
  overview: number;
};

/** Reads only the TIFF blocks needed for a window. GeoTIFF.js handles HTTP byte ranges. */
export async function readCogWindow(
  url: string,
  window: CogWindow,
  options: CogWindowOptions
): Promise<CogWindowResult> {
  const {provider, signal, outputSize, overview = 0} = options;
  const displayUrl = new URL(url);
  // Keep short-lived SAS credentials out of errors.
  if (displayUrl.searchParams.has('sig')) displayUrl.search = '';
  signal?.throwIfAborted();
  try {
    if (
      !window.every(Number.isSafeInteger) ||
      window[2] <= window[0] ||
      window[3] <= window[1] ||
      (outputSize && !outputSize.every(value => Number.isSafeInteger(value) && value > 0))
    ) {
      throw new Error(`invalid COG pixel window [${window}] or output size`);
    }
    const geotiff = await import('geotiff');
    const tiff = await geotiff.fromCustomClient(
      new (class extends geotiff.BaseClient {
        override async request(request?: RequestInit) {
          const range = new Headers(request?.headers).get('Range');
          if (!range) throw new Error('Expected a single COG byte range');
          const {bytes, headers} = await fetchCachedRange(
            provider,
            this.url,
            range,
            request?.signal ?? signal,
            options.displayCache ?? false
          );
          return new (class extends geotiff.BaseResponse {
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
      })(url),
      options.displayCache ? DISPLAY_COG_RANGE_OPTIONS : COG_RANGE_OPTIONS,
      signal
    );
    try {
      const baseImage = await tiff.getImage();
      const baseWidth = baseImage.getWidth();
      const baseHeight = baseImage.getHeight();
      let image = baseImage;
      let imageIndex = 0;
      if (overview === 'auto' && outputSize) {
        const imageCount = await tiff.getImageCount();
        for (let index = 1; index < imageCount; index++) {
          signal?.throwIfAborted();
          const candidate = await tiff.getImage(index);
          const directory = candidate.getFileDirectory();
          if (
            directory.getValue('SubfileType') !== 2 &&
            !((directory.getValue('NewSubfileType') ?? 0) & 1)
          )
            continue;

          const [left, top, right, bottom] = scaleCogWindow(
            window,
            baseWidth,
            baseHeight,
            candidate.getWidth(),
            candidate.getHeight()
          );
          if (
            [left, top, right, bottom].every(Number.isInteger) &&
            right - left >= outputSize[0] &&
            bottom - top >= outputSize[1] &&
            candidate.getWidth() * candidate.getHeight() < image.getWidth() * image.getHeight()
          ) {
            image = candidate;
            imageIndex = index;
          }
        }
      } else if (typeof overview === 'number' && overview !== 0) {
        if (!Number.isSafeInteger(overview) || overview < 0)
          throw new Error('invalid overview index');
        image = await tiff.getImage(overview);
        imageIndex = overview;
      }
      signal?.throwIfAborted();

      const [left, top, right, bottom] = scaleCogWindow(
        window,
        baseWidth,
        baseHeight,
        image.getWidth(),
        image.getHeight()
      );
      const noData = baseImage.getGDALNoData();
      if (options.displayCache && typeof Worker === 'function') decoderPool ??= new geotiff.Pool(2);
      const result = await image.readRasters({
        window: [Math.floor(left), Math.floor(top), Math.ceil(right), Math.ceil(bottom)],
        samples: options.bands && [...options.bands],
        width: outputSize?.[0],
        height: outputSize?.[1],
        resampleMethod: options.resampleMethod,
        fillValue: options.fillValue ?? noData ?? 0,
        interleave: false,
        pool: options.displayCache ? decoderPool : undefined,
        signal
      });
      return {
        width: result.width,
        height: result.height,
        bands: result,
        noData,
        overview: imageIndex
      };
    } finally {
      await tiff.close();
    }
  } catch (error) {
    signal?.throwIfAborted();
    throw new Error(
      `${provider} ${displayUrl}: ${error instanceof Error ? error.message : String(error)}`,
      {cause: error}
    );
  }
}

function scaleCogWindow(
  window: CogWindow,
  baseWidth: number,
  baseHeight: number,
  width: number,
  height: number
): CogWindow {
  const [left, top, right, bottom] = window;
  return [
    (left * width) / baseWidth,
    (top * height) / baseHeight,
    (right * width) / baseWidth,
    (bottom * height) / baseHeight
  ];
}
