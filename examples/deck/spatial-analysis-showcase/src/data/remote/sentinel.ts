// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type DatasetManifest,
  getRasterSpecForExtent,
  type ModuleRemoteRecipe,
  type RasterSpec,
  type RemoteExtent
} from '../dataset-types';
import {type CogWindow, readCogWindow} from './cog';
import type {RgbaImage} from './image';
import {EARTH_SEARCH, validateCogAssetUrl} from './providers';
import {fetchStacItem, type StacAsset, type StacItem} from './stac';

export const SENTINEL_COLLECTION = 'sentinel-2-l2a';
export const SENTINEL_C1_COLLECTION = 'sentinel-2-c1-l2a';
const SENTINEL_COG_LOCATIONS = {
  [SENTINEL_COLLECTION]: {
    origin: 'https://sentinel-cogs.s3.us-west-2.amazonaws.com',
    path: '/sentinel-s2-l2a-cogs/'
  },
  [SENTINEL_C1_COLLECTION]: {
    origin: 'https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com',
    path: '/sentinel-2-c1-l2a/'
  }
} as const;

export type ProjectedGrid = {
  bounds: [west: number, south: number, east: number, north: number];
  width: number;
  height: number;
  cellSize: number;
};

export function getProjectedGrid(
  manifest: DatasetManifest,
  raster: RasterSpec | undefined = manifest.raster
): ProjectedGrid {
  const bounds = raster?.['boundsProjected'];
  const cellSize = raster?.['cellSizeM'];
  if (
    !raster ||
    raster['projection'] !== 'EPSG:32610' ||
    !Array.isArray(bounds) ||
    bounds.length !== 4 ||
    !bounds.every(Number.isFinite) ||
    typeof cellSize !== 'number' ||
    !(cellSize > 0) ||
    bounds[2] - bounds[0] !== raster.width * cellSize ||
    bounds[3] - bounds[1] !== raster.height * cellSize
  ) {
    throw new Error(`${manifest.id}: expected a regular EPSG:32610 raster grid`);
  }
  return {
    bounds: [bounds[0], bounds[1], bounds[2], bounds[3]],
    width: raster.width,
    height: raster.height,
    cellSize
  };
}

export function fetchSentinelItem(item: string, signal?: AbortSignal): Promise<StacItem> {
  return fetchStacItem(SENTINEL_COLLECTION, item, {signal});
}

export function getSentinelAsset(
  item: StacItem,
  band: string,
  collection: keyof typeof SENTINEL_COG_LOCATIONS = SENTINEL_COLLECTION
): StacAsset {
  const itemUrl = `${EARTH_SEARCH.baseUrl}/collections/${collection}/items/${encodeURIComponent(item.id)}`;
  const asset = item.assets[band];
  if (typeof asset?.href !== 'string') {
    throw new Error(`${EARTH_SEARCH.name} ${itemUrl}: missing ${band} asset`);
  }
  const {origin, path} = SENTINEL_COG_LOCATIONS[collection];
  validateCogAssetUrl(asset.href, origin, path, itemUrl, EARTH_SEARCH.name);
  return asset;
}

/** Convert the aligned UTM grid to the asset's full-resolution pixel window. */
export async function readSentinelWindow(
  asset: StacAsset,
  grid: ProjectedGrid,
  signal?: AbortSignal,
  overview = 0,
  displayCache = false,
  bands: readonly number[] = [0]
) {
  const [cellWidth, rotationX, originEast, rotationY, cellHeight, originNorth] = Array.isArray(
    asset['proj:transform']
  )
    ? asset['proj:transform']
    : [];
  const shape = asset['proj:shape'];
  const [west, south, east, north] = grid.bounds;
  const window: CogWindow = [
    (west - originEast) / cellWidth,
    (north - originNorth) / cellHeight,
    (east - originEast) / cellWidth,
    (south - originNorth) / cellHeight
  ];
  if (
    rotationX !== 0 ||
    rotationY !== 0 ||
    !(cellWidth > 0 && cellHeight === -cellWidth) ||
    !Array.isArray(shape) ||
    shape.length !== 2 ||
    !shape.every(value => Number.isSafeInteger(value) && value > 0) ||
    !window.every(Number.isSafeInteger) ||
    !Number.isInteger(grid.cellSize / cellWidth) ||
    window[0] < 0 ||
    window[1] < 0 ||
    window[2] > shape[1] ||
    window[3] > shape[0]
  ) {
    throw new Error(`${EARTH_SEARCH.name} ${asset.href}: unsupported or misaligned Sentinel grid`);
  }
  const result = await readCogWindow(asset.href, window, {
    provider: EARTH_SEARCH.name,
    bands,
    overview,
    displayCache,
    signal
  });
  // Match the COG reader's enclosing window even when an overview's dimensions round up.
  const columnScale = Math.ceil(shape[1] / 2 ** overview) / shape[1];
  const rowScale = Math.ceil(shape[0] / 2 ** overview) / shape[0];
  const left = window[0] * columnScale;
  const top = window[1] * rowScale;
  const stepX = (grid.cellSize / cellWidth) * columnScale;
  const stepY = (grid.cellSize / cellWidth) * rowScale;
  return {
    values: result.bands[0],
    bands: result.bands,
    stride: result.width,
    left: left - Math.floor(left),
    top: top - Math.floor(top),
    stepX,
    stepY,
    noData: result.noData,
    roundStart: !displayCache
  };
}

type SentinelWindow = Awaited<ReturnType<typeof readSentinelWindow>>;

/** Average the area covered by a destination cell, excluding the COG's no-data samples. */
export function averageSentinelWindow(
  source: SentinelWindow,
  grid: ProjectedGrid
): Uint16Array<ArrayBuffer> {
  const {values, stride, left, top, stepX, stepY, noData} = source;
  const output = new Uint16Array(grid.width * grid.height);
  // GDAL's integer overview offsets round the start of the floating window. Any
  // fractional area before that offset uses the first available row or column.
  const firstColumn = source.roundStart ? Math.round(left) : 0;
  const firstRow = source.roundStart ? Math.round(top) : 0;
  for (let row = 0; row < grid.height; row++) {
    const upper = top + row * stepY;
    const lower = top + (row + 1) * stepY;
    for (let column = 0; column < grid.width; column++) {
      const start = left + column * stepX;
      const end = left + (column + 1) * stepX;
      let sum = 0;
      let area = 0;
      for (let sourceRow = Math.floor(upper); sourceRow < Math.ceil(lower); sourceRow++) {
        const height = Math.min(lower, sourceRow + 1) - Math.max(upper, sourceRow);
        for (let sourceColumn = Math.floor(start); sourceColumn < Math.ceil(end); sourceColumn++) {
          const value =
            values[Math.max(sourceRow, firstRow) * stride + Math.max(sourceColumn, firstColumn)];
          if (value === noData) continue;
          const width = Math.min(end, sourceColumn + 1) - Math.max(start, sourceColumn);
          const weight = width * height;
          area += weight;
          sum += weight * value;
        }
      }
      output[row * grid.width + column] = area ? Math.round(sum / area) : (noData ?? 0);
    }
  }
  return output;
}

export function sampleSentinelClasses(
  source: SentinelWindow,
  grid: ProjectedGrid
): Uint8Array<ArrayBuffer> {
  const {values, stride, left, top, stepX, stepY} = source;
  const output = new Uint8Array(grid.width * grid.height);
  for (let row = 0; row < grid.height; row++) {
    const sourceRow = Math.floor(top + (row + 0.5) * stepY);
    for (let column = 0; column < grid.width; column++) {
      const sourceColumn = Math.floor(left + (column + 0.5) * stepX);
      output[row * grid.width + column] = values[sourceRow * stride + sourceColumn];
    }
  }
  return output;
}

export function packClassPixels(values: Uint8Array, {width, height}: ProjectedGrid): RgbaImage {
  const pixels = new Uint8Array(width * height * 4);
  for (let index = 0; index < values.length; index++) {
    const offset = index * 4;
    pixels[offset] = values[index];
    pixels[offset + 1] = values[index];
    pixels[offset + 2] = values[index];
    pixels[offset + 3] = 255;
  }
  return {width, height, pixels};
}

/** Select the locked grid or the agreed regional grid for all bands and masks of a dataset. */
export function getSentinelGrid(
  manifest: DatasetManifest,
  recipe: ModuleRemoteRecipe,
  extent: RemoteExtent
): {grid: ProjectedGrid; display: boolean} {
  const raster = manifest.raster;
  if (!raster) throw new Error(`${manifest.id}: missing primary raster`);
  const display =
    extent === 'display' && Boolean(recipe.display || recipe.parameters?.['regional']);
  const spec = getRasterSpecForExtent(
    raster,
    manifest.remote?.[raster.file],
    display ? 'display' : 'test'
  );
  return {grid: getProjectedGrid(manifest, spec), display};
}

export async function* readSentinelTiles(
  manifest: DatasetManifest,
  acquisition: string,
  grid: ProjectedGrid,
  signal?: AbortSignal
): AsyncGenerator<{item: StacItem; grid: ProjectedGrid; column: number; row: number}> {
  const recipe = manifest.remote?.[manifest.raster?.file ?? ''];
  const items =
    recipe?.kind === 'module'
      ? (recipe.parameters?.['displayItems'] as Record<string, string[]> | undefined)?.[acquisition]
      : undefined;
  if (!items?.length) throw new Error(`${manifest.id}: no display tiles pinned for ${acquisition}`);
  for (const identifier of items) {
    const item = await fetchSentinelItem(identifier, signal);
    const red = getSentinelAsset(item, 'red');
    const transform = red['proj:transform'];
    const shape = red['proj:shape'];
    if (
      !Array.isArray(transform) ||
      !Array.isArray(shape) ||
      ![transform[0], transform[2], transform[4], transform[5], shape[0], shape[1]].every(
        Number.isFinite
      )
    ) {
      throw new Error(`${EARTH_SEARCH.name} ${red.href}: missing Sentinel tile geometry`);
    }
    const {
      bounds: [west, , , north],
      width,
      height,
      cellSize
    } = grid;
    const assetEast = transform[2] + shape[1] * transform[0];
    const assetSouth = transform[5] + shape[0] * transform[4];
    const column = Math.max(0, Math.ceil((transform[2] - west) / cellSize));
    const row = Math.max(0, Math.ceil((north - transform[5]) / cellSize));
    const endColumn = Math.min(width, Math.floor((assetEast - west) / cellSize));
    const endRow = Math.min(height, Math.floor((north - assetSouth) / cellSize));
    if (endColumn <= column || endRow <= row) continue;
    yield {
      item,
      column,
      row,
      grid: {
        bounds: [
          west + column * cellSize,
          north - endRow * cellSize,
          west + endColumn * cellSize,
          north - row * cellSize
        ],
        width: endColumn - column,
        height: endRow - row,
        cellSize
      }
    };
  }
}

/** Largest COG overview whose native pixels fit inside a display cell. */
export function getSentinelOverview(asset: StacAsset, grid: ProjectedGrid): number {
  const transform = asset['proj:transform'];
  const sourceCellSize = Array.isArray(transform) ? Number(transform[0]) : 0;
  if (!(sourceCellSize > 0))
    throw new Error(`${EARTH_SEARCH.name} ${asset.href}: missing cell size`);
  return Math.min(4, Math.max(0, Math.floor(Math.log2(grid.cellSize / sourceCellSize))));
}
