// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isRasterSampleValid} from '@loaders.gl/core/loader-utils';
import type {DatasetManifest, ModuleRemoteRecipe, RasterSpec} from '../../dataset-types';
import {EARTH_SEARCH} from '../providers';
import {
  averageSentinelWindow,
  fetchSentinelItem,
  getProjectedGrid,
  getSentinelGrid,
  getSentinelOverview,
  getSentinelReflectanceCalibration,
  getSentinelAsset,
  type ProjectedGrid,
  readSentinelTiles,
  readSentinelWindow,
  sampleSentinelClasses,
  SENTINEL_COLLECTION
} from '../sentinel';
import {fetchStacItemBytes} from '../stac';
import type {RemoteRecipeModule} from './index';

const BANDS = ['blue', 'green', 'red', 'nir', 'swir16', 'swir22'] as const;
const IDLE_SIGNAL = new AbortController().signal;

type SceneFiles = Map<string, ArrayBuffer>;
type SpectralScenes = {
  completed: Map<string, SceneFiles>;
  pending: WeakMap<AbortSignal, Map<string, Promise<SceneFiles>>>;
};

const scenesByManifest = new WeakMap<DatasetManifest, SpectralScenes>();

const rebuild: RemoteRecipeModule = async ({
  manifest,
  file,
  recipe,
  extent = 'display',
  signal
}) => {
  if (file === 'regional-dnbr.bin') {
    if (extent !== 'display') throw new Error(`${manifest.id}/${file}: display only`);
    return buildRegionalChange(manifest, recipe, signal);
  }
  const label = /(?:^|_)(before|after)(?:\.bin|-source\.json)$/.exec(file)?.[1];
  const scenes = manifest.properties?.['scenes'] as {label: string; scene: string}[] | undefined;
  const item = scenes?.find(scene => scene.label === label)?.scene;
  if (!label || !item) throw new Error(`${manifest.id}/${file}: missing pinned Sentinel item`);
  const itemUrl = `${EARTH_SEARCH.baseUrl}/collections/${SENTINEL_COLLECTION}/items/${item}`;
  if (file === `${label}-source.json`) {
    return fetchStacItemBytes(SENTINEL_COLLECTION, item, {signal});
  }

  const {grid} = getSentinelGrid(manifest, recipe, extent);
  const outputs = await loadSpectralScene(
    manifest,
    label,
    item,
    itemUrl,
    grid,
    signal ?? IDLE_SIGNAL
  );
  const bytes = outputs.get(file);
  if (!bytes) throw new Error(`${manifest.id}/${file}: unknown spectral file`);
  return bytes;
};

async function loadSpectralScene(
  manifest: DatasetManifest,
  label: string,
  item: string,
  itemUrl: string,
  grid: ProjectedGrid,
  signal: AbortSignal
): Promise<SceneFiles> {
  const cacheKey = label;
  let cache = scenesByManifest.get(manifest);
  if (!cache) {
    cache = {completed: new Map(), pending: new WeakMap()};
    scenesByManifest.set(manifest, cache);
  }
  const completed = cache.completed.get(cacheKey);
  if (completed) return completed;

  // Share the seven reads among simultaneous band and mask requests for this scene.
  // Requests with a different abort signal can proceed independently.
  let pending = cache.pending.get(signal);
  if (!pending) {
    pending = new Map();
    cache.pending.set(signal, pending);
  }
  let result = pending.get(cacheKey);
  if (!result) {
    result = buildSpectralScene(label, item, itemUrl, grid, signal);
    pending.set(cacheKey, result);
  }
  try {
    const outputs = await result;
    cache.completed.set(cacheKey, outputs);
    return outputs;
  } finally {
    pending.delete(cacheKey);
  }
}

async function buildSpectralScene(
  label: string,
  itemId: string,
  itemUrl: string,
  grid: ProjectedGrid,
  signal: AbortSignal,
  displayCache = false
): Promise<SceneFiles> {
  const item = await fetchSentinelItem(itemId, signal);
  if (!(Number(item.properties['s2:processing_baseline']) < 4)) {
    throw new Error(`${EARTH_SEARCH.name} ${itemUrl}: unsupported processing baseline`);
  }
  const count = grid.width * grid.height;
  const validity = new Uint8Array(count).fill(1);
  const landValidity = new Uint8Array(count).fill(1);
  const classifications = await readSentinelWindow(
    getSentinelAsset(item, 'scl'),
    grid,
    signal,
    0,
    displayCache
  );
  const {values, raster, stride, stepX, stepY} = classifications;
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const cell = row * grid.width + column;
      for (let sourceRow = row * stepY; sourceRow < (row + 1) * stepY; sourceRow++) {
        for (
          let sourceColumn = column * stepX;
          sourceColumn < (column + 1) * stepX;
          sourceColumn++
        ) {
          const category = isRasterSampleValid(raster, sourceColumn, sourceRow, 0)
            ? values[sourceRow * stride + sourceColumn]
            : 0;
          if (category !== 4 && category !== 5) {
            landValidity[cell] = 0;
            if (category !== 6) validity[cell] = 0;
          }
        }
      }
    }
  }

  // Limit concurrent native reads. Keep only the 60 m output of each completed COG.
  const reflectance = new Map<string, Float32Array<ArrayBuffer>>();
  for (let index = 0; index < BANDS.length; index += 2) {
    await Promise.all(BANDS.slice(index, index + 2).map(readBand));
  }
  const outputs: SceneFiles = new Map();
  for (const [band, bandValues] of reflectance) {
    for (let index = 0; index < count; index++) {
      if (!validity[index]) bandValues[index] = Number.NaN;
    }
    outputs.set(`${band}_${label}.bin`, bandValues.buffer);
  }
  for (let index = 0; index < count; index++) landValidity[index] &= validity[index];
  outputs.set(`validity_${label}.bin`, validity.buffer);
  outputs.set(`land_valid_${label}.bin`, landValidity.buffer);
  return outputs;

  async function readBand(band: (typeof BANDS)[number]): Promise<void> {
    const asset = getSentinelAsset(item, band);
    const {scale = 0.0001, offset = 0} = asset['raster:bands']?.[0] ?? {};
    if (scale !== 0.0001 || offset !== 0) {
      throw new Error(`${EARTH_SEARCH.name} ${asset.href}: unexpected reflectance calibration`);
    }
    const {values, raster, stride, stepX, stepY} = await readSentinelWindow(
      asset,
      grid,
      signal,
      0,
      displayCache
    );
    const output = new Float32Array(count);
    for (let row = 0; row < grid.height; row++) {
      for (let column = 0; column < grid.width; column++) {
        let sum = 0;
        const cell = row * grid.width + column;
        for (let sourceRow = row * stepY; sourceRow < (row + 1) * stepY; sourceRow++) {
          for (
            let sourceColumn = column * stepX;
            sourceColumn < (column + 1) * stepX;
            sourceColumn++
          ) {
            const value = values[sourceRow * stride + sourceColumn];
            if (!value || !isRasterSampleValid(raster, sourceColumn, sourceRow, 0))
              validity[cell] = 0;
            sum += value;
          }
        }
        output[cell] = (sum / (stepX * stepY)) * scale;
      }
    }
    reflectance.set(band, output);
  }
}

/** A separate, coarser regional view. The teaching rasters keep their own sample grid. */
async function buildRegionalChange(
  manifest: DatasetManifest,
  recipe: ModuleRemoteRecipe,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const grid = getProjectedGrid(manifest, {
    ...manifest.raster,
    ...recipe.display
  } as RasterSpec);
  const acquisitions = manifest.properties?.['scenes'] as {scene: string}[];
  const [before, after] = await Promise.all(acquisitions.map(({scene}) => readBurnRatio(scene)));
  const change = new Float32Array(before.length);
  for (let index = 0; index < change.length; index++) change[index] = before[index] - after[index];
  return change.buffer;

  async function readBurnRatio(acquisition: string): Promise<Float32Array> {
    const values = new Float32Array(grid.width * grid.height).fill(Number.NaN);
    for await (const tile of readSentinelTiles(manifest, acquisition, grid, signal)) {
      const [nir, swir, classification] = await Promise.all(
        ['nir', 'swir22', 'scl'].map(band => {
          const asset = tile.getAsset(band);
          return readSentinelWindow(
            asset,
            tile.grid,
            signal,
            getSentinelOverview(asset, tile.grid),
            true
          );
        })
      );
      const nearInfrared = averageSentinelWindow(nir, tile.grid);
      const shortwave = averageSentinelWindow(swir, tile.grid);
      const nearInfraredCalibration = getSentinelReflectanceCalibration(nir);
      const shortwaveCalibration = getSentinelReflectanceCalibration(swir);
      // A common scale cancels without changing the legacy ratio's rounding.
      const useRawRatio =
        Number.isFinite(nearInfraredCalibration.scale) &&
        nearInfraredCalibration.scale !== 0 &&
        nearInfraredCalibration.scale === shortwaveCalibration.scale &&
        nearInfraredCalibration.offset === 0 &&
        shortwaveCalibration.offset === 0;
      const classes = sampleSentinelClasses(classification, tile.grid);
      for (let row = 0; row < tile.grid.height; row++) {
        const start = (tile.row + row) * grid.width + tile.column;
        for (let column = 0; column < tile.grid.width; column++) {
          const source = row * tile.grid.width + column;
          const destination = start + column;
          if (
            Number.isNaN(values[destination]) &&
            (classes[source] === 4 || classes[source] === 5) &&
            nearInfrared[source] &&
            shortwave[source]
          ) {
            const nearInfraredReflectance = useRawRatio
              ? nearInfrared[source]
              : nearInfrared[source] * nearInfraredCalibration.scale +
                nearInfraredCalibration.offset;
            const shortwaveReflectance = useRawRatio
              ? shortwave[source]
              : shortwave[source] * shortwaveCalibration.scale + shortwaveCalibration.offset;
            const total = nearInfraredReflectance + shortwaveReflectance;
            if (Number.isFinite(total) && total !== 0) {
              values[destination] = (nearInfraredReflectance - shortwaveReflectance) / total;
            }
          }
        }
      }
    }
    return values;
  }
}

export default rebuild;
