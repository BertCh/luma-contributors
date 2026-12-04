// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isRasterSampleValid, type NumericRasterData} from '@loaders.gl/core/loader-utils';
import {RASTER_WINDOW_WORD_BYTES, type RasterWindowDescription} from './raster-window-parameters';

/** Packs one owned, immutable upload: value/validity pairs by band, then the complete word. */
export function packRasterWindow(
  raster: NumericRasterData,
  description: RasterWindowDescription,
  alphaBand: number | undefined,
  uploadBytes: number
): ArrayBuffer {
  const {bands, pixelCount, availablePixelBounds} = description;
  const [left, top, right, bottom] = availablePixelBounds;
  const data = raster.data;
  const sourcePixelCount = raster.width * raster.height;
  const sourcePixelStride = raster.interleaved ? raster.bandCount : 1;
  const staging = new ArrayBuffer(uploadBytes);
  const planeBytes = pixelCount * RASTER_WINDOW_WORD_BYTES;
  const readBand = (payloadBandIndex: number) => {
    const source = Array.isArray(data) ? data[payloadBandIndex] : data;
    const base = Array.isArray(data)
      ? 0
      : raster.interleaved
        ? payloadBandIndex
        : payloadBandIndex * sourcePixelCount;
    return (sourcePixel: number) => source[base + sourcePixel * sourcePixelStride];
  };
  const alpha = alphaBand === undefined ? undefined : {index: alphaBand, read: readBand(alphaBand)};
  const planes = bands.map(({format, payloadBandIndex}, index) => {
    const byteOffset = 2 * index * planeBytes;
    const ArrayType =
      format === 'uint32' ? Uint32Array : format === 'sint32' ? Int32Array : Float32Array;
    return {
      values: new ArrayType(staging, byteOffset, pixelCount),
      validity: new Uint32Array(staging, byteOffset + planeBytes, pixelCount),
      read: readBand(payloadBandIndex),
      payloadBandIndex
    };
  });

  let pixel = 0;
  for (let row = top; row < bottom; row++) {
    for (let column = left; column < right; column++, pixel++) {
      const sourcePixel = row * raster.width + column;
      const alphaValid =
        !alpha ||
        (alpha.read(sourcePixel) > 0 && isRasterSampleValid(raster, column, row, alpha.index));
      for (const {values, validity, read, payloadBandIndex} of planes) {
        const rawValue = read(sourcePixel);
        values[pixel] = rawValue;
        // Test nodata in the source representation before a float64 value can round onto a
        // sentinel. Integer samples retain all 32 bits. Float64 overflow is invalid.
        validity[pixel] = Number(
          (alphaValid || payloadBandIndex === alphaBand) &&
            Number.isFinite(values[pixel]) &&
            isRasterSampleValid(raster, column, row, payloadBandIndex)
        );
      }
    }
  }
  new Uint32Array(staging, uploadBytes - RASTER_WINDOW_WORD_BYTES, 1)[0] = 1;
  return staging;
}
