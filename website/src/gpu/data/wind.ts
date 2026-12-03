// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RemoteExtent} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import {fetchValidated} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/fetch-cache';
import manifest from '../../../../examples/deck/spatial-analysis-showcase/public/data/gfs-wind/manifest.json';
import {getPublicUrl} from '../../public-url';
import {sampleGrid} from './sample-grid';

const WINDOWS = {
  test: {width: 64, height: 40, file: 'helene-wind.bin'},
  display: {
    width: manifest.raster.width,
    height: manifest.raster.height,
    file: 'helene-wind-display.bin'
  }
} as const;

const PROVIDER = 'NOAA GFS';
const {uRange, vRange} = manifest.properties.wind10m;
const [west, south, east, north] = manifest.raster.bounds;

/** Eastward scale relative to northward scale at the center of each sampled display row. */
export function getHeleneLongitudeScale(row: number, rows: number): number {
  const latitudeSpan = north - south;
  const latitude = north - ((row + 0.5) * latitudeSpan) / rows;
  return latitudeSpan / ((east - west) * Math.cos((latitude * Math.PI) / 180));
}
const components = new Map<RemoteExtent, ReturnType<typeof loadWind>>();

async function loadWind(extent: RemoteExtent) {
  const {width, height, file} = WINDOWS[extent];
  const url = new URL(getPublicUrl(`data/${file}`), globalThis.location.href).href;
  const cellCount = width * height;
  const byteLength = cellCount * 2;
  try {
    const bytes = await fetchValidated(PROVIDER, url, undefined, async response => {
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.byteLength !== byteLength) {
        throw new Error(`expected ${byteLength} wind raster bytes, got ${bytes.byteLength}`);
      }
      return bytes;
    });
    return {
      east: Float32Array.from(
        {length: cellCount},
        (_, cell) => uRange[0] + (bytes[cell * 2] * (uRange[1] - uRange[0])) / 255
      ),
      north: Float32Array.from(
        {length: cellCount},
        (_, cell) => vRange[0] + (bytes[cell * 2 + 1] * (vRange[1] - vRange[0])) / 255
      )
    };
  } catch (error) {
    throw new Error(`${PROVIDER} ${url}: ${String(error)}`, {cause: error});
  }
}

/** NOAA GFS 10 m wind, 2024-09-27 02 UTC. Output is north-up in m/s. */
export async function sampleHeleneWind(
  columns: number,
  rows: number,
  extent: RemoteExtent = 'display'
) {
  let pending = components.get(extent);
  if (!pending) {
    pending = loadWind(extent).catch(error => {
      components.delete(extent);
      throw error;
    });
    components.set(extent, pending);
  }
  const {east, north} = await pending;
  const {width, height} = WINDOWS[extent];
  return {
    east: sampleGrid(east, width, height, columns, rows, 0, extent === 'display'),
    north: sampleGrid(north, width, height, columns, rows, 0, extent === 'display')
  };
}
