// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {utmToLngLat} from '../../../engine/utm-projection';
import {readCogWindow} from '../cog';
import type {RgbaImage} from '../image';
import {getPlanetaryComputerToken} from '../planetary-computer';
import {PLANETARY_COMPUTER, validateCogAssetUrl, XYZ_PROVIDERS} from '../providers';
import {
  averageSentinelWindow,
  fetchSentinelItem,
  getSentinelGrid,
  getSentinelOverview,
  getSentinelAsset,
  packClassPixels,
  type ProjectedGrid,
  readSentinelTiles,
  readSentinelWindow,
  sampleSentinelClasses
} from '../sentinel';
import {fetchStacItem} from '../stac';
import {decodeTerrariumElevation, quantiseTerrariumElevation} from '../terrarium';
import {fetchXyzMosaic} from '../xyz';
import type {RemoteRecipeModule} from './index';

const SENTINEL_BANDS: Readonly<Record<string, string>> = {
  B04: 'red',
  B08: 'nir',
  B12: 'swir22',
  scl: 'scl'
};
const WORLDCOVER_COLLECTION = 'esa-worldcover';

const rebuild: RemoteRecipeModule = async ({
  manifest,
  file,
  recipe,
  extent = 'display',
  signal
}) => {
  const {grid, display} = getSentinelGrid(manifest, recipe, extent);
  if (file === 'dem.png') {
    const zoom = recipe.parameters?.[display ? 'displayZoom' : 'zoom'];
    if (typeof zoom !== 'number') throw new Error(`${manifest.id}/${file}: missing terrain zoom`);
    return rebuildTerrain(grid, zoom, signal);
  }
  if (file === 'worldcover.png') {
    const item = recipe.parameters?.['item'];
    if (typeof item !== 'string')
      throw new Error(`${manifest.id}/${file}: missing WorldCover item`);
    const overview = display ? Number(recipe.parameters?.['displayOverview']) : 0;
    return rebuildWorldCover(grid, item, overview, display, signal);
  }

  const [, bandName, acquisition] =
    /^(B04|B08|B12|scl)_(before|after)\.(?:bin|png)$/.exec(file) ?? [];
  const scenes = manifest.properties?.['sceneStats'] as Record<string, {scene: string}> | undefined;
  const scene = scenes?.[acquisition]?.scene;
  if (!scene || !bandName) throw new Error(`${manifest.id}/${file}: missing pinned Sentinel item`);

  if (display) {
    const values = new Uint16Array(grid.width * grid.height);
    for await (const tile of readSentinelTiles(manifest, scene, grid, signal)) {
      const asset = getSentinelAsset(tile.item, SENTINEL_BANDS[bandName]);
      const source = await readSentinelWindow(
        asset,
        tile.grid,
        signal,
        getSentinelOverview(asset, tile.grid),
        true
      );
      const samples =
        bandName === 'scl'
          ? sampleSentinelClasses(source, tile.grid)
          : averageSentinelWindow(source, tile.grid);
      for (let row = 0; row < tile.grid.height; row++) {
        const start = (tile.row + row) * grid.width + tile.column;
        for (let column = 0; column < tile.grid.width; column++) {
          values[start + column] ||= samples[row * tile.grid.width + column];
        }
      }
    }
    return bandName === 'scl' ? packClassPixels(Uint8Array.from(values), grid) : values.buffer;
  }

  const item = await fetchSentinelItem(scene, signal);
  const source = await readSentinelWindow(
    getSentinelAsset(item, SENTINEL_BANDS[bandName]),
    grid,
    signal
  );
  return bandName === 'scl'
    ? packClassPixels(sampleSentinelClasses(source, grid), grid)
    : averageSentinelWindow(source, grid).buffer;
};

async function rebuildTerrain(
  grid: ProjectedGrid,
  zoom: number,
  signal?: AbortSignal
): Promise<RgbaImage> {
  const {
    bounds: [west, , , north],
    width,
    height,
    cellSize
  } = grid;
  const provider = XYZ_PROVIDERS['aws-terrarium'];
  const worldSize = provider.tileSize * 2 ** zoom;
  const count = width * height;
  const sourceColumns = new Float64Array(count);
  const sourceRows = new Float64Array(count);
  let left = Infinity;
  let right = -Infinity;
  let top = Infinity;
  let bottom = -Infinity;
  for (let row = 0; row < height; row++) {
    signal?.throwIfAborted();
    for (let column = 0; column < width; column++) {
      const [longitude, latitude] = utmToLngLat(
        west + (column + 0.5) * cellSize,
        north - (row + 0.5) * cellSize,
        10
      );
      const sourceColumn = ((longitude + 180) / 360) * worldSize - 0.5;
      const mercatorLatitude = Math.asinh(Math.tan((latitude * Math.PI) / 180));
      const sourceRow = ((Math.PI - mercatorLatitude) / (2 * Math.PI)) * worldSize - 0.5;
      const index = row * width + column;
      sourceColumns[index] = sourceColumn;
      sourceRows[index] = sourceRow;
      left = Math.min(left, Math.floor(sourceColumn));
      right = Math.max(right, Math.ceil(sourceColumn));
      top = Math.min(top, Math.floor(sourceRow));
      bottom = Math.max(bottom, Math.ceil(sourceRow));
    }
  }
  const mosaic = await fetchXyzMosaic(
    provider,
    zoom,
    [left, top, right - left + 1, bottom - top + 1],
    {signal}
  );
  const elevations = new Float32Array(mosaic.width * mosaic.height);
  for (let index = 0; index < elevations.length; index++) {
    const offset = index * 4;
    elevations[index] = decodeTerrariumElevation(
      mosaic.pixels[offset],
      mosaic.pixels[offset + 1],
      mosaic.pixels[offset + 2]
    );
  }

  const pixels = new Uint8Array(count * 4);
  for (let index = 0; index < count; index++) {
    const sourceColumn = sourceColumns[index] - left;
    const sourceRow = sourceRows[index] - top;
    const floorColumn = Math.floor(sourceColumn);
    const floorRow = Math.floor(sourceRow);
    const horizontal = sourceColumn - floorColumn;
    const vertical = sourceRow - floorRow;
    const upperLeft = floorRow * mosaic.width + floorColumn;
    const upperRight = floorRow * mosaic.width + Math.min(floorColumn + 1, mosaic.width - 1);
    const lowerLeft = Math.min(floorRow + 1, mosaic.height - 1) * mosaic.width + floorColumn;
    const lowerRight =
      Math.min(floorRow + 1, mosaic.height - 1) * mosaic.width +
      Math.min(floorColumn + 1, mosaic.width - 1);
    const elevation =
      (1 - vertical) *
        ((1 - horizontal) * elevations[upperLeft] + horizontal * elevations[upperRight]) +
      vertical * ((1 - horizontal) * elevations[lowerLeft] + horizontal * elevations[lowerRight]);
    const encoded = (quantiseTerrariumElevation(elevation, 0.5) + 32768) * 256;
    const offset = index * 4;
    pixels[offset] = (encoded >>> 16) & 255;
    pixels[offset + 1] = (encoded >>> 8) & 255;
    pixels[offset + 2] = encoded & 255;
    pixels[offset + 3] = 255;
  }
  return {width, height, pixels};
}

async function rebuildWorldCover(
  grid: ProjectedGrid,
  itemId: string,
  overview: number,
  displayCache: boolean,
  signal?: AbortSignal
): Promise<RgbaImage> {
  const {
    bounds: [west, , , north],
    width,
    height,
    cellSize
  } = grid;
  const item = await fetchStacItem(WORLDCOVER_COLLECTION, itemId, {
    endpoint: PLANETARY_COMPUTER,
    signal
  });
  const asset = item.assets['map'];
  const transform = asset?.['proj:transform'];
  const itemUrl = `${PLANETARY_COMPUTER.baseUrl}/collections/${WORLDCOVER_COLLECTION}/items/${itemId}`;
  if (typeof asset?.href !== 'string' || !Array.isArray(transform) || transform.length < 6) {
    throw new Error(`${PLANETARY_COMPUTER.name} ${itemUrl}: missing WorldCover COG transform`);
  }
  const url = validateCogAssetUrl(
    asset.href,
    'https://ai4edataeuwest.blob.core.windows.net',
    '/esa-worldcover/v200/2021/map/',
    itemUrl,
    PLANETARY_COMPUTER.name
  );
  const [cellWidth, rotationX, originLongitude, rotationY, cellHeight, originLatitude] = transform;
  if (
    !transform.every(Number.isFinite) ||
    !(cellWidth > 0 && cellHeight < 0) ||
    rotationX !== 0 ||
    rotationY !== 0
  ) {
    throw new Error(`${PLANETARY_COMPUTER.name} ${url.href}: unsupported WorldCover grid`);
  }

  const [, south, east] = grid.bounds;
  const corners = [
    project(west, north),
    project(east, north),
    project(west, south),
    project(east, south)
  ];
  const columns = corners.map(([column]) => column);
  const rows = corners.map(([, row]) => row);
  // The pinned footprint lies east of the UTM central meridian, where both source
  // coordinates reach their extrema at these four corners.
  const left = Math.floor(Math.min(...columns));
  const right = Math.ceil(Math.max(...columns));
  const top = Math.floor(Math.min(...rows));
  const bottom = Math.ceil(Math.max(...rows));

  url.search = await getPlanetaryComputerToken(WORLDCOVER_COLLECTION, signal);
  const source = await readCogWindow(url.href, [left, top, right, bottom], {
    provider: PLANETARY_COMPUTER.name,
    bands: [0],
    overview,
    displayCache,
    signal
  });
  const values = source.bands[0];
  const classes = new Uint8Array(width * height);
  const shape = asset['proj:shape'] as [number, number];
  const columnScale = Math.ceil(shape[1] / 2 ** overview) / shape[1];
  const rowScale = Math.ceil(shape[0] / 2 ** overview) / shape[0];
  const sourceLeft = Math.floor(left * columnScale);
  const sourceTop = Math.floor(top * rowScale);
  const areas = new Float64Array(256);
  const upperCorners = new Float64Array(width * 2);
  const lowerCorners = new Float64Array(width * 2);
  for (let row = 0; row < height; row++) {
    signal?.throwIfAborted();
    // Rasterio/GDAL warps each scanline's upper-left and lower-right cell corners
    // separately, using the default 0.125-source-pixel approximation tolerance.
    projectScanline(upperCorners, west, north - row * cellSize);
    projectScanline(lowerCorners, west + cellSize, north - (row + 1) * cellSize);
    for (let column = 0; column < width; column++) {
      const start = upperCorners[column * 2] * columnScale - sourceLeft;
      const stop = lowerCorners[column * 2] * columnScale - sourceLeft;
      const upper = upperCorners[column * 2 + 1] * rowScale - sourceTop;
      const lower = lowerCorners[column * 2 + 1] * rowScale - sourceTop;
      let mode = 0;
      let largestArea = 0;
      areas.fill(0);
      for (let sourceRow = Math.floor(upper); sourceRow < Math.ceil(lower); sourceRow++) {
        const vertical = Math.min(lower, sourceRow + 1) - Math.max(upper, sourceRow);
        for (let sourceColumn = Math.floor(start); sourceColumn < Math.ceil(stop); sourceColumn++) {
          const value = values[sourceRow * source.width + sourceColumn];
          if (value === source.noData) continue;
          const horizontal = Math.min(stop, sourceColumn + 1) - Math.max(start, sourceColumn);
          areas[value] += horizontal * vertical;
          if (areas[value] > largestArea) {
            mode = value;
            largestArea = areas[value];
          }
        }
      }
      classes[row * width + column] = mode;
    }
  }
  return packClassPixels(classes, grid);

  function project(easting: number, northing: number): [number, number] {
    const [longitude, latitude] = utmToLngLat(easting, northing, 10);
    return [(longitude - originLongitude) / cellWidth, (latitude - originLatitude) / cellHeight];
  }

  function projectScanline(output: Float64Array, start: number, northing: number): void {
    projectSegment(0, width - 1);

    function projectSegment(first: number, last: number): void {
      const [firstColumn, firstRow] = project(start + first * cellSize, northing);
      if (last <= first + 1) {
        for (let index = first; index <= last; index++) {
          const [column, row] = project(start + index * cellSize, northing);
          output[index * 2] = column;
          output[index * 2 + 1] = row;
        }
        return;
      }
      const [lastColumn, lastRow] = project(start + last * cellSize, northing);
      const columnStep = (lastColumn - firstColumn) / (last - first);
      const rowStep = (lastRow - firstRow) / (last - first);
      const middle = Math.floor((first + last) / 2);
      const [middleColumn, middleRow] = project(start + middle * cellSize, northing);
      const error =
        Math.abs(middleColumn - (firstColumn + (middle - first) * columnStep)) +
        Math.abs(middleRow - (firstRow + (middle - first) * rowStep));
      if (error > 0.125) {
        projectSegment(first, middle - 1);
        projectSegment(middle, last);
        return;
      }
      for (let index = first; index <= last; index++) {
        output[index * 2] = firstColumn + (index - first) * columnStep;
        output[index * 2 + 1] = firstRow + (index - first) * rowStep;
      }
    }
  }
}

export default rebuild;
