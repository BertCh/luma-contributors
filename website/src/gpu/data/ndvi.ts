// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import manifestJson from '../../../../examples/deck/spatial-analysis-showcase/public/data/ndvi-timeseries/manifest.json';
import type {
  DatasetManifest,
  RemoteExtent
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import rebuild from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/recipes/ndvi-timeseries';
import {
  DISPLAY_RASTERS,
  FOCUSED_SENTINEL_HEIGHT,
  FOCUSED_SENTINEL_WIDTH,
  NDVI_HEIGHT,
  NDVI_WIDTH
} from './display-raster-assets';
import {fetchDisplayRaster} from './display-raster-fetch';

export type SceneProgress = (completed: number, total: number) => void;

const manifest = manifestJson as unknown as DatasetManifest;
const DATE_COUNT = manifestJson.properties.scenes.length;

export async function loadNdviExtract() {
  return (await rebuild({
    manifest,
    file: 'ndvi.bin',
    recipe: {kind: 'module', providers: ['earth-search']},
    extent: 'test'
  })) as ArrayBuffer;
}

/** Cell-major NDVI observations across the full window. Nearest lookup preserves the QA mask. */
export async function sampleNdviSeries(
  columns: number,
  rows: number,
  dateIndices: readonly number[],
  onProgress?: SceneProgress,
  extent: RemoteExtent = 'display'
) {
  const {width, height} =
    extent === 'test' ? manifestJson.raster : {width: NDVI_WIDTH, height: NDVI_HEIGHT};
  return sampleNdviWindow(columns, rows, dateIndices, width, height, onProgress, () =>
    extent === 'test'
      ? loadNdviExtract()
      : fetchDisplayRaster(DISPLAY_RASTERS.ndvi.data, width * height * DATE_COUNT)
  );
}

/** NDVI on the canvas-shaped native 20 m window in the Dixie Fire study area. */
export function sampleFocusedNdviSeries(
  columns: number,
  rows: number,
  dateIndices: readonly number[],
  onProgress?: SceneProgress
) {
  const width = FOCUSED_SENTINEL_WIDTH;
  const height = FOCUSED_SENTINEL_HEIGHT;
  return sampleNdviWindow(columns, rows, dateIndices, width, height, onProgress, () =>
    fetchDisplayRaster(DISPLAY_RASTERS.focusedNdvi.data, width * height * DATE_COUNT)
  );
}

async function sampleNdviWindow(
  columns: number,
  rows: number,
  dateIndices: readonly number[],
  width: number,
  height: number,
  onProgress: SceneProgress | undefined,
  load: () => Promise<ArrayBuffer>
) {
  const cellCount = width * height;
  onProgress?.(0, dateIndices.length);
  const data = await load();
  const output = new Float32Array(columns * rows * dateIndices.length);
  dateIndices.forEach((dateIndex, slice) => {
    const bytes = new Uint8Array(data, dateIndex * cellCount, cellCount);
    for (let row = 0; row < rows; row++) {
      const sourceRow = Math.floor(((row + 0.5) * height) / rows);
      for (let column = 0; column < columns; column++) {
        const sourceColumn = Math.floor(((column + 0.5) * width) / columns);
        const value = bytes[sourceRow * width + sourceColumn];
        output[(row * columns + column) * dateIndices.length + slice] = value
          ? value / 127.5 - 1
          : Number.NaN;
      }
    }
  });
  onProgress?.(dateIndices.length, dateIndices.length);
  return output;
}
