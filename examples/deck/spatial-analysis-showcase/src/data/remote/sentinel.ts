// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {STACItem, STACSearchQuery} from '@loaders.gl/ogc/stac';
import {
  isRasterSampleValid,
  type NumericRasterData,
  type RasterAffineTransform,
  type RasterBandMetadata
} from '@loaders.gl/core/loader-utils';
import {
  type DatasetManifest,
  getRasterSpecForExtent,
  type ModuleRemoteRecipe,
  type RasterSpec,
  type RemoteExtent
} from '../dataset-types';
import {type CogWindow, readCogWindow} from './cog';
import type {RgbaImage} from './image';
import {EARTH_SEARCH, type ProviderCredit, validateCogAssetUrl} from './providers';
import {fetchStacItem, searchEarthSearchItems, type StacAsset, type StacItem} from './stac';

export const SENTINEL_COLLECTION = 'sentinel-2-l2a';
export const SENTINEL_C1_COLLECTION = 'sentinel-2-c1-l2a';
const SENTINEL_GRID_CRS = 'EPSG:32610';
// The showcase encodes unsupported reflectance and Sentinel SCL no-data as zero.
const SENTINEL_INVALID_SAMPLE = 0;
const SEARCH_ASSET_CRS = Symbol('Sentinel search asset CRS');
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

// An absent marker denotes a pinned asset. Null marks a searched asset with no usable CRS code.
type SentinelWindowAsset = StacAsset & {[SEARCH_ASSET_CRS]?: string | null};
type GetSentinelWindowAsset = (band: string) => SentinelWindowAsset;
type SentinelDisplayItem = {item: StacItem; getAsset: GetSentinelWindowAsset};

export type SentinelCollection = keyof typeof SENTINEL_COG_LOCATIONS;

export type SentinelSceneQuery = Omit<STACSearchQuery, 'collections' | 'signal'> & {
  collection?: SentinelCollection;
};

export type SentinelSearchScene = {
  /** The Item as returned by the source, including all extension metadata and links. */
  item: STACItem;
  credit: ProviderCredit;
  /** Select a named COG band for readSentinelWindow using the item's collection URL policy. */
  getAsset: GetSentinelWindowAsset;
};

/** A showcase grid in EPSG:32610. */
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
    raster['projection'] !== SENTINEL_GRID_CRS ||
    !Array.isArray(bounds) ||
    bounds.length !== 4 ||
    !bounds.every(Number.isFinite) ||
    typeof cellSize !== 'number' ||
    !(cellSize > 0) ||
    bounds[2] - bounds[0] !== raster.width * cellSize ||
    bounds[3] - bounds[1] !== raster.height * cellSize
  ) {
    throw new Error(`${manifest.id}: expected a regular ${SENTINEL_GRID_CRS} raster grid`);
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

/** Search the pinned Earth Search Sentinel collections without downloading any COGs. */
export async function* searchSentinelScenes(
  {collection = SENTINEL_COLLECTION, ...query}: SentinelSceneQuery,
  signal?: AbortSignal
): AsyncGenerator<SentinelSearchScene> {
  signal?.throwIfAborted();
  const searchUrl = `${EARTH_SEARCH.baseUrl}/search`;
  if (!Object.hasOwn(SENTINEL_COG_LOCATIONS, collection)) {
    throw new Error(`${EARTH_SEARCH.name} ${searchUrl}: unsupported Sentinel collection`);
  }
  const ids = query.ids?.length ? [...query.ids] : undefined;
  const requestedIds = ids && new Set(ids);
  for await (const item of searchEarthSearchItems({
    ...query,
    ids,
    collections: [collection],
    signal
  })) {
    if (
      item.collection !== collection ||
      !item.id ||
      (requestedIds && !requestedIds.has(item.id)) ||
      !item.properties ||
      typeof item.properties !== 'object' ||
      Array.isArray(item.properties)
    ) {
      throw new Error(
        `${EARTH_SEARCH.name} ${searchUrl}: invalid Sentinel search item identity or properties`
      );
    }
    yield {
      item,
      credit: {...EARTH_SEARCH},
      getAsset: band => {
        const asset = getSentinelAsset(item, band, collection);
        const {
          'proj:shape': shape = item.properties['proj:shape'],
          'proj:transform': transform = item.properties['proj:transform']
        } = asset;
        return {
          ...asset,
          'proj:shape': shape,
          'proj:transform': transform,
          [SEARCH_ASSET_CRS]: resolveSearchAssetCrs(asset, item.properties)
        };
      }
    };
  }
}

export function getSentinelAsset(
  item: StacItem,
  band: string,
  collection: SentinelCollection = SENTINEL_COLLECTION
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

function resolveSearchAssetCrs(
  asset: StacAsset,
  properties: StacItem['properties']
): string | null {
  // A CRS declared on the asset takes precedence over the Item's default CRS.
  const declaresCrs = ['proj:code', 'proj:epsg', 'proj:wkt2', 'proj:projjson'].some(field =>
    Object.hasOwn(asset, field)
  );
  const projection = declaresCrs ? asset : properties;
  const code = projection['proj:code'];
  const epsg = projection['proj:epsg'];
  if (typeof code === 'string') return code;
  if (code === undefined && typeof epsg === 'number' && Number.isSafeInteger(epsg) && epsg > 0) {
    return `EPSG:${epsg}`;
  }
  return null;
}

function validateSearchAssetGrid(asset: SentinelWindowAsset): void {
  const crs = asset[SEARCH_ASSET_CRS];
  if (crs !== undefined && crs !== SENTINEL_GRID_CRS) {
    throw new Error(
      `${EARTH_SEARCH.name} ${asset.href}: expected Sentinel asset CRS ${SENTINEL_GRID_CRS}, got ${crs ?? 'an unknown CRS'}`
    );
  }
}

/** Convert the aligned UTM grid to the asset's full-resolution pixel window. */
export async function readSentinelWindow(
  asset: SentinelWindowAsset,
  grid: ProjectedGrid,
  signal?: AbortSignal,
  overview = 0,
  displayCache = false,
  bands: readonly number[] = [0]
) {
  signal?.throwIfAborted();
  validateSearchAssetGrid(asset);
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
  const {
    scale: [columnScale, rowScale],
    fractionalWindow,
    window: nativeWindow
  } = result.nativeGrid;
  const [nativeLeft, nativeTop] = nativeWindow;
  const [left, top] = fractionalWindow;
  const stepX = (grid.cellSize / cellWidth) * columnScale;
  const stepY = (grid.cellSize / cellWidth) * rowScale;
  const payload = result.raster;
  // STAC supplies the validated pixel lattice when the TIFF has no embedded affine.
  const transform: RasterAffineTransform = payload.transform ?? [
    cellWidth / columnScale,
    0,
    originEast + (nativeLeft * cellWidth) / columnScale,
    0,
    cellHeight / rowScale,
    originNorth + (nativeTop * cellHeight) / rowScale
  ];
  const geometry = {crs: payload.crs ?? SENTINEL_GRID_CRS, transform};
  const calibrate = (band: RasterBandMetadata): RasterBandMetadata => ({
    ...band,
    scale: asset['raster:bands']?.[band.index]?.scale ?? band.scale,
    offset: asset['raster:bands']?.[band.index]?.offset ?? band.offset,
    noData:
      band.noData ?? result.noData ?? getAssetNoData(asset['raster:bands']?.[band.index]?.nodata)
  });
  const raster: NumericRasterData =
    payload.dtype === 'mixed'
      ? {...payload, ...geometry, bands: payload.bands.map(calibrate)}
      : {...payload, ...geometry, bands: payload.bands?.map(calibrate)};
  return {
    values: result.bands[0],
    bands: result.bands,
    stride: result.width,
    left: left - nativeLeft,
    top: top - nativeTop,
    stepX,
    stepY,
    noData: raster.bands?.[0]?.noData ?? result.noData,
    raster,
    roundStart: !displayCache
  };
}

function getAssetNoData(nodata: number | string | undefined): number | null {
  if (typeof nodata !== 'number' && typeof nodata !== 'string') return null;
  if (typeof nodata === 'string' && !nodata.trim()) return null;
  const value = Number(nodata);
  // The raster validity helper already excludes NaN and infinities.
  return Number.isFinite(value) ? value : null;
}

type SentinelWindow = Awaited<ReturnType<typeof readSentinelWindow>>;

/** Read the selected band's calibration, with the pinned Earth Search reflectance convention. */
export function getSentinelReflectanceCalibration(source: SentinelWindow): {
  scale: number;
  offset: number;
} {
  const {scale = 0.0001, offset = 0} = source.raster.bands?.[0] ?? {};
  return {scale, offset};
}

/** Average valid source support. Encode cells without support as zero. */
export function averageSentinelWindow(
  source: SentinelWindow,
  grid: ProjectedGrid
): Uint16Array<ArrayBuffer> {
  const {values, raster, stride, left, top, stepX, stepY} = source;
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
          const sampleRow = Math.max(sourceRow, firstRow);
          const sampleColumn = Math.max(sourceColumn, firstColumn);
          if (!isRasterSampleValid(raster, sampleColumn, sampleRow, 0)) continue;
          const value = values[sampleRow * stride + sampleColumn];
          const width = Math.min(end, sourceColumn + 1) - Math.max(start, sourceColumn);
          const weight = width * height;
          area += weight;
          sum += weight * value;
        }
      }
      output[row * grid.width + column] = area ? Math.round(sum / area) : SENTINEL_INVALID_SAMPLE;
    }
  }
  return output;
}

export function sampleSentinelClasses(
  source: SentinelWindow,
  grid: ProjectedGrid
): Uint8Array<ArrayBuffer> {
  const {values, raster, stride, left, top, stepX, stepY} = source;
  const output = new Uint8Array(grid.width * grid.height);
  for (let row = 0; row < grid.height; row++) {
    const sourceRow = Math.floor(top + (row + 0.5) * stepY);
    for (let column = 0; column < grid.width; column++) {
      const sourceColumn = Math.floor(left + (column + 0.5) * stepX);
      output[row * grid.width + column] = isRasterSampleValid(raster, sourceColumn, sourceRow, 0)
        ? values[sourceRow * stride + sourceColumn]
        : SENTINEL_INVALID_SAMPLE;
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
): AsyncGenerator<SentinelDisplayItem & {grid: ProjectedGrid; column: number; row: number}> {
  const recipe = manifest.remote?.[manifest.raster?.file ?? ''];
  const items =
    recipe?.kind === 'module'
      ? (recipe.parameters?.['displayItems'] as Record<string, string[]> | undefined)?.[acquisition]
      : undefined;
  if (!items?.length) throw new Error(`${manifest.id}: no display tiles pinned for ${acquisition}`);
  const searchDisplayItems =
    recipe?.kind === 'module' && recipe.parameters?.['searchDisplayItems'] === true;
  for await (const scene of readSentinelDisplayItems(items, searchDisplayItems, signal)) {
    const red = scene.getAsset('red');
    validateSearchAssetGrid(red);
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
      ...scene,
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

/** Keep manifest order for overlapping display tiles even if the search returns another order. */
async function* readSentinelDisplayItems(
  items: readonly string[],
  search: boolean,
  signal?: AbortSignal
): AsyncGenerator<SentinelDisplayItem> {
  if (!search) {
    for (const identifier of items) {
      const item = await fetchSentinelItem(identifier, signal);
      yield {item, getAsset: band => getSentinelAsset(item, band)};
    }
    return;
  }

  const searchUrl = `${EARTH_SEARCH.baseUrl}/search`;
  const found = new Map<string, SentinelDisplayItem>();
  for await (const scene of searchSentinelScenes({ids: items}, signal)) {
    const {item, getAsset} = scene;
    if (found.has(item.id)) {
      throw new Error(`${EARTH_SEARCH.name} ${searchUrl}: duplicate Sentinel item ${item.id}`);
    }
    found.set(item.id, {item, getAsset});
  }
  const ordered = items.map(identifier => {
    const scene = found.get(identifier);
    if (!scene) {
      throw new Error(`${EARTH_SEARCH.name} ${searchUrl}: missing Sentinel item ${identifier}`);
    }
    return scene;
  });
  for (const scene of ordered) {
    signal?.throwIfAborted();
    yield scene;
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
