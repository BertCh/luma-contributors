// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetManifest, RasterSpec} from '../dataset-types';
import {fetchValidated} from './fetch-cache';
import type {RemoteFile, RemoteRecipeModule} from './recipes';

export const DISPLAY_DELIVERY_PATH = 'showcase-display';
export const NDVI_PREVIEW_DATE = '2021-09-21';
export const CANYON_PREVIEW_FILE = 'canyon-preview.png';
export const CANYON_TERRAIN_FILE = 'canyon-dem.png';

export function getDisplayPayloadName(file: string): string {
  return `${file}.gzip.bin`;
}

export function getNdviSliceName(index: number): string {
  return `ndvi-${index.toString().padStart(2, '0')}.bin.gzip.bin`;
}

export function getDisplayDeliveryUrl(
  base: string,
  manifest: DatasetManifest,
  file: string
): string {
  const delivery = manifest.displayDelivery;
  if (!delivery) throw new Error(`${manifest.id}: missing display delivery revision`);
  return `${base}${DISPLAY_DELIVERY_PATH}/${manifest.id}/v${delivery.revision}/${file}`;
}

export function fetchDisplayPreview(
  base: string,
  manifest: DatasetManifest,
  signal?: AbortSignal,
  file = 'preview.png'
): Promise<ImageBitmap> {
  const url = getDisplayDeliveryUrl(base, manifest, file);
  return fetchValidated(getDisplayProvider(manifest.id, file), url, signal, async response => {
    const image = await createImageBitmap(await response.blob());
    if (signal?.aborted) {
      image.close();
      signal.throwIfAborted();
    }
    return image;
  });
}

export function fetchDisplayTerrain(
  base: string,
  manifest: DatasetManifest,
  {width, height}: RasterSpec,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const url = getDisplayDeliveryUrl(base, manifest, CANYON_TERRAIN_FILE);
  return fetchValidated(
    getDisplayProvider(manifest.id, CANYON_TERRAIN_FILE),
    url,
    signal,
    async response => {
      const bytes = await response.arrayBuffer();
      const image = await createImageBitmap(new Blob([bytes]));
      try {
        if (image.width !== width || image.height !== height) {
          throw new Error(`expected ${width}×${height} terrain pixels`);
        }
        return bytes;
      } finally {
        image.close();
      }
    }
  );
}

export function getDisplayProvider(dataset: string, file: string): string {
  if (dataset === 'dixie-fire') {
    if (file === 'dem.png' || file === CANYON_PREVIEW_FILE || file === CANYON_TERRAIN_FILE)
      return 'AWS Terrain Tiles display delivery';
    if (file === 'worldcover.png')
      return 'ESA WorldCover / Microsoft Planetary Computer display delivery';
  }
  return 'Copernicus Sentinel-2 / Earth Search display delivery';
}

export async function loadDeliveredRaster(
  base: string,
  {manifest, recipe, file, signal, onProgress}: Parameters<RemoteRecipeModule>[0]
): Promise<RemoteFile> {
  const spec = [manifest.raster, ...Object.values(manifest.rasters ?? {})].find(
    candidate => candidate?.file === file
  );
  const raster = recipe.display ?? spec ?? manifest.raster;
  if (!raster) throw new Error(`${manifest.id}/${file}: missing display dimensions`);
  const pixelCount = raster.width * raster.height;
  const controller = new AbortController();
  const readSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  const provider = getDisplayProvider(manifest.id, file);
  if (file === 'ndvi.bin') {
    const dates = manifest.properties?.['dates'] as string[];
    const stack = new Uint8Array(pixelCount * dates.length);
    const latestBurn = dates.indexOf(NDVI_PREVIEW_DATE);
    const order = [
      latestBurn,
      ...dates.map((_, index) => index).filter(index => index !== latestBurn)
    ].filter(index => index >= 0);
    let next = 0;
    let completed = 0;
    onProgress?.(0, stack.byteLength);
    try {
      await Promise.all(
        Array.from({length: 4}, async () => {
          while (next < order.length) {
            const index = order[next++];
            stack.set(
              new Uint8Array(await read(getNdviSliceName(index), pixelCount)),
              index * pixelCount
            );
            onProgress?.(++completed * pixelCount, stack.byteLength);
          }
        })
      );
    } catch (error) {
      controller.abort(error);
      throw error;
    }
    return stack.buffer;
  }
  const image = file.endsWith('.png');
  // Spectral validity files are one byte per pixel on the primary raster grid.
  const bytesPerPixel = image ? 4 : (Number(spec?.encoding.match(/(8|16|32)-bin$/)?.[1]) || 8) / 8;
  const bytes = await read(getDisplayPayloadName(file), pixelCount * bytesPerPixel);
  if (!image) return bytes;
  return {width: raster.width, height: raster.height, pixels: new Uint8Array(bytes)};

  function read(name: string, expectedBytes: number): Promise<ArrayBuffer> {
    const url = getDisplayDeliveryUrl(base, manifest, name);
    return fetchValidated(provider, url, readSignal, async response => {
      if (!response.body) throw new Error('missing gzip data');
      const bytes = await new Response(
        response.body.pipeThrough(new DecompressionStream('gzip'))
      ).arrayBuffer();
      if (bytes.byteLength !== expectedBytes) {
        throw new Error(`expected ${expectedBytes} decoded bytes, received ${bytes.byteLength}`);
      }
      return bytes;
    });
  }
}
