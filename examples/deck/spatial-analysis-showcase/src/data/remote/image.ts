// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RgbaImage = {
  width: number;
  height: number;
  /** Row-major red, green, blue and alpha bytes. */
  pixels: Uint8Array<ArrayBuffer>;
};

export async function decodeImagePixels(blob: Blob): Promise<RgbaImage> {
  const bitmap = await createImageBitmap(blob, {
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none'
  });
  try {
    const {width, height} = bitmap;
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext('2d', {willReadFrequently: true});
    if (!context) throw new Error('2D canvas unavailable for raster decoding');
    context.drawImage(bitmap, 0, 0);
    const {data} = context.getImageData(0, 0, width, height);
    return {width, height, pixels: new Uint8Array(data.buffer, data.byteOffset, data.byteLength)};
  } finally {
    bitmap.close();
  }
}

/** Encodes a remote image for callers that still consume a PNG response. */
export async function encodeImagePng(image: RgbaImage): Promise<Blob> {
  const {width, height, pixels} = image;
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas unavailable for raster encoding');
  const clamped = new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  context.putImageData(new ImageData(clamped, width, height), 0, 0);
  return canvas.convertToBlob({type: 'image/png'});
}
