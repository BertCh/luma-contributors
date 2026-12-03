// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import manifestJson from '../../../../examples/deck/spatial-analysis-showcase/public/data/dixie-spectral/manifest.json';
import type {
  DatasetManifest,
  RemoteExtent
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import rebuild from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes/dixie-spectral';
import {
  DISPLAY_RASTERS,
  FOCUSED_SENTINEL_HEIGHT,
  FOCUSED_SENTINEL_WIDTH,
  JULY_BANDS,
  REFLECTANCE_HEIGHT,
  REFLECTANCE_WIDTH,
  SEPTEMBER_BANDS
} from './display-raster-assets';
import {fetchDisplayRaster} from './display-raster-fetch';
import {sampleGrid} from './sample-grid';

const manifest = manifestJson as unknown as DatasetManifest;
const CELL_COUNT = REFLECTANCE_WIDTH * REFLECTANCE_HEIGHT;
const BURN_RATIO_BANDS = ['nir', 'swir22'] as const;
type Scene = 'before' | 'after';
type Band = Exclude<(typeof JULY_BANDS)[number], 'scl'>;

/** The original showcase binary remains available for live hash comparison. */
export async function loadSpectralExtract(scene: Scene, band: Band) {
  return (await rebuild({
    manifest,
    file: `${band}_${scene}.bin`,
    recipe: {kind: 'module', providers: ['earth-search']},
    extent: 'test'
  })) as ArrayBuffer;
}

async function sampleBands(
  scene: Scene,
  bands: readonly Band[],
  columns: number,
  rows: number,
  extent: RemoteExtent,
  screenClouds: boolean
) {
  if (extent === 'test') {
    return Promise.all(
      bands.map(async band =>
        sampleGrid(
          new Float32Array(await loadSpectralExtract(scene, band)),
          manifestJson.raster.width,
          manifestJson.raster.height,
          columns,
          rows
        )
      )
    );
  }
  const archiveBands: readonly (Band | 'scl')[] = scene === 'before' ? JULY_BANDS : SEPTEMBER_BANDS;
  const filename =
    scene === 'before' ? DISPLAY_RASTERS.reflectance.data : DISPLAY_RASTERS.burnRatio.data;
  const data = new Uint16Array(
    await fetchDisplayRaster(
      filename,
      archiveBands.length * CELL_COUNT * Uint16Array.BYTES_PER_ELEMENT
    )
  );
  const classOffset = (archiveBands.length - 1) * CELL_COUNT;
  return bands.map(band => {
    const offset = archiveBands.indexOf(band) * CELL_COUNT;
    const values = data.subarray(offset, offset + CELL_COUNT);
    const samples = screenClouds
      ? Float32Array.from(values, (value, cell) => {
          const category = data[classOffset + cell];
          return value && (category === 4 || category === 5 || category === 6) ? value : Number.NaN;
        })
      : values;
    return sampleGrid(samples, REFLECTANCE_WIDTH, REFLECTANCE_HEIGHT, columns, rows, 0, true).map(
      value => value * 0.0001
    );
  });
}

/** Aligned NIR and SWIR2 for the burn ratio comparison, with NaN for unobserved cells. */
export async function sampleBurnRatioReflectance(
  scene: Scene,
  columns: number,
  rows: number,
  extent: RemoteExtent = 'display'
) {
  const [nearInfrared, shortwaveInfrared2] = await sampleBands(
    scene,
    BURN_RATIO_BANDS,
    columns,
    rows,
    extent,
    true
  );
  return {nearInfrared, shortwaveInfrared2};
}

/** July NIR reflectance at a native-scale 20 m over the focused Feather River window. */
export async function sampleFocusedNearInfrared(columns: number, rows: number) {
  const data = new Uint16Array(
    await fetchDisplayRaster(
      DISPLAY_RASTERS.focusedNir.data,
      FOCUSED_SENTINEL_WIDTH * FOCUSED_SENTINEL_HEIGHT * Uint16Array.BYTES_PER_ELEMENT
    )
  );
  return sampleGrid(
    data,
    FOCUSED_SENTINEL_WIDTH,
    FOCUSED_SENTINEL_HEIGHT,
    columns,
    rows,
    0,
    true
  ).map(value => value * 0.0001);
}

/** Sentinel-2 L2A surface reflectance, Feather River watershed on July 13, 2021. */
export async function sampleReflectance(
  columns: number,
  rows: number,
  extent: RemoteExtent = 'display'
) {
  const [blue, green, red, nearInfrared, shortwaveInfrared, shortwaveInfrared2] = await sampleBands(
    'before',
    ['blue', 'green', 'red', 'nir', 'swir16', 'swir22'],
    columns,
    rows,
    extent,
    false
  );
  return {blue, green, red, nearInfrared, shortwaveInfrared, shortwaveInfrared2};
}
