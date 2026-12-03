// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import manifest from '../../../../examples/deck/spatial-analysis-showcase/public/data/grand-canyon-dem/manifest.json';
import type {
  RemoteExtent,
  XyzMosaicRecipe
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import type {RgbaImage} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/image';
import {XYZ_PROVIDERS} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/providers';
import {
  decodeTerrariumElevation,
  processTerrarium
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/terrarium';
import {fetchXyzMosaic} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/xyz';
import {cacheRaster} from './live-raster-cache';
import {averageTerrainGrid} from './sample-grid';

const DISPLAY = {width: 2048, height: 1280, longitude: -112.09, latitude: 36.104, zoom: 12};
// The inner gorge and neighboring ridges around the Colorado River and Bright Angel Creek.
const LOCAL = {...DISPLAY, width: 640, height: 400, zoom: 13};
type ElevationWindow = 'regional' | 'local';

const EARTH_CIRCUMFERENCE = 2 * Math.PI * 6378137;
const PROVIDER = XYZ_PROVIDERS['aws-terrarium'];
const TEST = manifest.remote['dem.png'] as XyzMosaicRecipe;

function nativeGroundSpacing(zoom: number) {
  return (
    (EARTH_CIRCUMFERENCE * Math.cos((DISPLAY.latitude * Math.PI) / 180)) /
    (PROVIDER.tileSize * 2 ** zoom)
  );
}

/** Rebuild the locked showcase image or the wider website mosaic at native tile resolution. */
export async function loadElevationImage(extent: RemoteExtent = 'display'): Promise<RgbaImage> {
  if (extent === 'test') {
    const image = await fetchXyzMosaic(PROVIDER, TEST.zoom, [
      ...TEST.originPixel,
      TEST.width,
      TEST.height
    ]);
    processTerrarium(image, TEST);
    return image;
  }
  return loadLiveImage(DISPLAY);
}

async function loadLiveImage({width, height, zoom, longitude, latitude}: typeof DISPLAY) {
  const worldPixels = PROVIDER.tileSize * 2 ** zoom;
  const centerX = worldPixels * (longitude / 360 + 0.5);
  const centerY =
    worldPixels * (0.5 - Math.asinh(Math.tan((latitude * Math.PI) / 180)) / (2 * Math.PI));
  return fetchXyzMosaic(PROVIDER, zoom, [
    Math.round(centerX - width / 2),
    Math.round(centerY - height / 2),
    width,
    height
  ]);
}

function decodeElevations({pixels, width, height}: RgbaImage) {
  const values = new Float32Array(width * height);
  for (let cell = 0; cell < values.length; cell++) {
    const offset = cell * 4;
    values[cell] = decodeTerrariumElevation(pixels[offset], pixels[offset + 1], pixels[offset + 2]);
  }
  return values.buffer;
}

const loadDisplay = cacheRaster(
  'grand-canyon-display-z12-v1',
  DISPLAY.width * DISPLAY.height * Float32Array.BYTES_PER_ELEMENT,
  async () => decodeElevations(await loadElevationImage())
);

const loadLocal = cacheRaster(
  'grand-canyon-inner-gorge-z13-v1',
  LOCAL.width * LOCAL.height * Float32Array.BYTES_PER_ELEMENT,
  async () => decodeElevations(await loadLiveImage(LOCAL))
);

/** Load measured terrain, then sample it at the requested operation grid. */
export async function prepareElevation(
  extent: RemoteExtent = 'display',
  window: ElevationWindow = 'regional'
) {
  const {width, height, zoom} = extent === 'test' ? TEST : window === 'local' ? LOCAL : DISPLAY;
  const elevation = new Float32Array(
    extent === 'test'
      ? decodeElevations(await loadElevationImage('test'))
      : await (window === 'local' ? loadLocal() : loadDisplay())
  );
  return (columns: number, rows: number) => ({
    elevation: averageTerrainGrid(elevation, width, height, columns, rows),
    cellSize: Math.min(width / columns, height / rows) * nativeGroundSpacing(zoom)
  });
}

export async function sampleElevation(
  columns: number,
  rows: number,
  extent?: RemoteExtent,
  window?: ElevationWindow
) {
  return (await prepareElevation(extent, window))(columns, rows);
}

/** Elevation mapped to the [0,1] input range of scalar raster operations. */
export function normalizeElevation(elevation: Float32Array): Float32Array {
  let low = Infinity;
  let high = -Infinity;
  for (const value of elevation) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  const range = Math.max(1, high - low);
  return elevation.map(value => (value - low) / range);
}
