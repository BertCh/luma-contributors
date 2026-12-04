// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  averageSentinelWindow,
  fetchSentinelItem,
  getSentinelGrid,
  getSentinelOverview,
  getSentinelReflectanceCalibration,
  getSentinelAsset,
  type ProjectedGrid,
  readSentinelTiles,
  readSentinelWindow,
  sampleSentinelClasses
} from '../sentinel';
import type {StacAsset} from '../stac';
import type {RemoteRecipeModule} from './index';

const DAY_MILLISECONDS = 86_400_000;
const FIRST_DAY = Date.UTC(2017, 0, 1);
const EXCLUDED_CLASSES = new Set([0, 1, 3, 8, 9, 10, 11]);
const REFLECTANCE_OVERVIEW = 3;
const CLASSIFICATION_OVERVIEW = 2;
const CONCURRENT_SCENES = 3;

const rebuild: RemoteRecipeModule = async ({
  manifest,
  file,
  recipe,
  extent = 'display',
  signal,
  onProgress
}) => {
  const scenes = (manifest.properties?.['scenes'] ?? []) as {scene: string; date: string}[];
  if (!scenes.length || scenes.length !== manifest.raster?.depth) {
    throw new Error(`${manifest.id}: missing pinned Sentinel acquisitions for the time stack`);
  }
  if (file === 'days.bin') {
    const bytes = new ArrayBuffer(scenes.length * Uint16Array.BYTES_PER_ELEMENT);
    const view = new DataView(bytes);
    scenes.forEach(({date}, index) => {
      view.setUint16(
        index * Uint16Array.BYTES_PER_ELEMENT,
        (Date.parse(date) - FIRST_DAY) / DAY_MILLISECONDS,
        true
      );
    });
    return bytes;
  }
  if (file !== 'ndvi.bin') throw new Error(`${manifest.id}/${file}: unknown NDVI file`);

  const {grid, display} = getSentinelGrid(manifest, recipe, extent);
  const count = grid.width * grid.height;
  const stack = new Uint8Array(count * scenes.length);
  const controller = new AbortController();
  const readSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  let nextSlice = 0;
  let complete = 0;
  const concurrency = display ? 2 : CONCURRENT_SCENES;
  onProgress?.(0, stack.byteLength);
  try {
    await Promise.all(Array.from({length: Math.min(concurrency, scenes.length)}, writeSlices));
  } catch (error) {
    controller.abort(error);
    throw error;
  }
  return stack.buffer;

  async function writeSlices(): Promise<void> {
    while (nextSlice < scenes.length) {
      readSignal.throwIfAborted();
      const slice = nextSlice++;
      const acquisition = scenes[slice].scene;
      if (display) {
        for await (const tile of readSentinelTiles(manifest, acquisition, grid, readSignal)) {
          writeTile(
            await buildTile(tile.getAsset, tile.grid),
            tile.grid,
            tile.column,
            tile.row,
            slice
          );
        }
      } else {
        const item = await fetchSentinelItem(acquisition, readSignal);
        stack.set(await buildTile(band => getSentinelAsset(item, band), grid), slice * count);
      }
      onProgress?.(++complete * count, stack.byteLength);
    }
  }

  async function buildTile(
    getAsset: (band: string) => StacAsset,
    tileGrid: ProjectedGrid
  ): Promise<Uint8Array> {
    // Preserve GDAL's 80 m overview for the locked extract. Use coarser windows for display.
    const [redSource, infraredSource, classSource] = await Promise.all(
      ['red', 'nir', 'scl'].map(band => {
        const asset = getAsset(band);
        const overview = display
          ? getSentinelOverview(asset, tileGrid)
          : band === 'scl'
            ? CLASSIFICATION_OVERVIEW
            : REFLECTANCE_OVERVIEW;
        return readSentinelWindow(asset, tileGrid, readSignal, overview, display);
      })
    );
    const red = averageSentinelWindow(redSource, tileGrid);
    const infrared = averageSentinelWindow(infraredSource, tileGrid);
    const redCalibration = getSentinelReflectanceCalibration(redSource);
    const infraredCalibration = getSentinelReflectanceCalibration(infraredSource);
    const classes = sampleSentinelClasses(classSource, tileGrid);
    const tile = new Uint8Array(tileGrid.width * tileGrid.height);
    for (let index = 0; index < tile.length; index++) {
      if (!red[index] || !infrared[index] || EXCLUDED_CLASSES.has(classes[index])) continue;
      const redReflectance = red[index] * redCalibration.scale + redCalibration.offset;
      const infraredReflectance =
        infrared[index] * infraredCalibration.scale + infraredCalibration.offset;
      const total = infraredReflectance + redReflectance;
      if (!Number.isFinite(total) || total <= 0.01) continue;
      const indexValue = (infraredReflectance - redReflectance) / total;
      const encoded = (indexValue + 1) * 127.5;
      const lower = Math.floor(encoded);
      const rounded = encoded - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(encoded);
      tile[index] = Math.max(1, Math.min(255, rounded));
    }
    return tile;
  }

  function writeTile(
    values: Uint8Array,
    tile: ProjectedGrid,
    column: number,
    row: number,
    slice: number
  ): void {
    for (let tileRow = 0; tileRow < tile.height; tileRow++) {
      const start = slice * count + (row + tileRow) * grid.width + column;
      for (let tileColumn = 0; tileColumn < tile.width; tileColumn++) {
        const destination = start + tileColumn;
        if (!stack[destination]) stack[destination] = values[tileRow * tile.width + tileColumn];
      }
    }
  }
};

export default rebuild;
