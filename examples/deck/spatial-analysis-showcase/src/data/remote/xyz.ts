// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fetchValidated} from './fetch-cache';
import {decodeImagePixels, type RgbaImage} from './image';
import type {XyzProvider} from './providers';

const TILE_CONCURRENCY = 8;

export type PixelWindow = readonly [
  originX: number,
  originY: number,
  width: number,
  height: number
];

export type TileIntersection = {
  tileX: number;
  tileY: number;
  sourceX: number;
  sourceY: number;
  destinationX: number;
  destinationY: number;
  width: number;
  height: number;
};

/** Enumerates intersecting XYZ tiles in row-major order. Right and bottom edges are exclusive. */
export function getXyzTiles(
  zoom: number,
  tileSize: number,
  window: PixelWindow
): TileIntersection[] {
  const [originX, originY, width, height] = window;
  const worldSize = 2 ** zoom * tileSize;
  const endX = originX + width;
  const endY = originY + height;
  if (
    ![zoom, tileSize, ...window, worldSize].every(Number.isSafeInteger) ||
    zoom < 0 ||
    tileSize <= 0 ||
    originX < 0 ||
    originY < 0 ||
    width <= 0 ||
    height <= 0 ||
    endX > worldSize ||
    endY > worldSize
  ) {
    throw new Error(`Invalid XYZ pixel window [${window}] at zoom ${zoom} (tile size ${tileSize})`);
  }

  const tiles: TileIntersection[] = [];
  for (let tileY = Math.floor(originY / tileSize); tileY * tileSize < endY; tileY++) {
    for (let tileX = Math.floor(originX / tileSize); tileX * tileSize < endX; tileX++) {
      const tileOriginX = tileX * tileSize;
      const tileOriginY = tileY * tileSize;
      const left = Math.max(originX, tileOriginX);
      const top = Math.max(originY, tileOriginY);
      tiles.push({
        tileX,
        tileY,
        sourceX: left - tileOriginX,
        sourceY: top - tileOriginY,
        destinationX: left - originX,
        destinationY: top - originY,
        width: Math.min(endX, tileOriginX + tileSize) - left,
        height: Math.min(endY, tileOriginY + tileSize) - top
      });
    }
  }
  return tiles;
}

/** Mosaics a global Web Mercator pixel window without resampling. */
export async function fetchXyzMosaic(
  provider: XyzProvider,
  zoom: number,
  window: PixelWindow,
  options: {signal?: AbortSignal; year?: number} = {}
): Promise<RgbaImage> {
  options.signal?.throwIfAborted();
  const {name, urlTemplate, tileSize} = provider;
  if (zoom > provider.maxZoom) throw new Error(`${name} ${urlTemplate}: zoom ${zoom} unavailable`);
  if (urlTemplate.includes('{year}') && !Number.isSafeInteger(options.year)) {
    throw new Error(`${name} ${urlTemplate}: a layer year is required`);
  }
  const tiles = getXyzTiles(zoom, tileSize, window);
  const [, , width, height] = window;
  const pixels = new Uint8Array(width * height * 4);
  const controller = new AbortController();
  const signal = options.signal
    ? AbortSignal.any([controller.signal, options.signal])
    : controller.signal;
  let nextTile = 0;

  try {
    await Promise.all(Array.from({length: Math.min(TILE_CONCURRENCY, tiles.length)}, copyTiles));
  } catch (error) {
    controller.abort(error);
    throw error;
  }
  return {width, height, pixels};

  async function copyTiles(): Promise<void> {
    while (nextTile < tiles.length) {
      signal.throwIfAborted();
      const tile = tiles[nextTile++];
      const url = urlTemplate
        .replace('{z}', String(zoom))
        .replace('{x}', String(tile.tileX))
        .replace('{y}', String(tile.tileY))
        .replace('{year}', String(options.year));
      const image = await fetchValidated(name, url, signal, async response => {
        const image = await decodeImagePixels(await response.blob());
        if (image.width !== tileSize || image.height !== tileSize) {
          throw new Error(
            `expected ${tileSize}×${tileSize} pixels, got ${image.width}×${image.height}`
          );
        }
        return image;
      });
      for (let row = 0; row < tile.height; row++) {
        const source = ((tile.sourceY + row) * tileSize + tile.sourceX) * 4;
        const destination = ((tile.destinationY + row) * width + tile.destinationX) * 4;
        pixels.set(image.pixels.subarray(source, source + tile.width * 4), destination);
      }
    }
  }
}
