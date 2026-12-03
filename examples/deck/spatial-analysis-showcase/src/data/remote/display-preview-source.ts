// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DatasetManifest, RasterSpec} from '../dataset-types';
import type {RgbaImage} from './image';
import {XYZ_PROVIDERS} from './providers';
import {decodeTerrariumElevation, processTerrarium} from './terrarium';
import {fetchXyzMosaic} from './xyz';
import {
  getProjectedGrid,
  getSentinelAsset,
  readSentinelTiles,
  readSentinelWindow
} from './sentinel';

/** Build the temporary regional imagery layer from Sentinel-2's 8-bit visual asset. */
export async function rebuildTrueColourPreview(
  manifest: DatasetManifest,
  acquisition: string
): Promise<RgbaImage> {
  const preview = manifest.displayDelivery?.preview;
  const grid = getProjectedGrid(manifest, {
    ...manifest.raster,
    ...preview,
    cellSizeM: preview
      ? (preview.boundsProjected[2] - preview.boundsProjected[0]) / preview.width
      : 0
  } as RasterSpec);
  // Half the analysis resolution is enough for the first colour image.
  const previewGrid = {
    ...grid,
    width: grid.width / 2,
    height: grid.height / 2,
    cellSize: grid.cellSize * 2
  };
  const pixels = new Uint8Array(previewGrid.width * previewGrid.height * 4);
  for await (const tile of readSentinelTiles(manifest, acquisition, previewGrid)) {
    const visual = getSentinelAsset(tile.item, 'visual');
    const {bands, stride, left, top, stepX, stepY} = await readSentinelWindow(
      visual,
      tile.grid,
      undefined,
      4,
      true,
      [0, 1, 2]
    );
    for (let row = 0; row < tile.grid.height; row++) {
      const sourceRow = Math.floor(top + (row + 0.5) * stepY);
      for (let column = 0; column < tile.grid.width; column++) {
        const sourceColumn = Math.floor(left + (column + 0.5) * stepX);
        const source = sourceRow * stride + sourceColumn;
        const target = ((tile.row + row) * previewGrid.width + tile.column + column) * 4;
        if (pixels[target + 3] || !bands.some(band => band[source])) continue;
        pixels[target] = bands[0][source];
        pixels[target + 1] = bands[1][source];
        pixels[target + 2] = bands[2][source];
        pixels[target + 3] = 255;
      }
    }
  }
  return {width: previewGrid.width, height: previewGrid.height, pixels};
}

/** A small terrain preview for the Canyon start of the two-landscape Least Cost Paths scene. */
export async function rebuildCanyonPreview(manifest: DatasetManifest): Promise<RgbaImage> {
  const recipe = manifest.remote?.[manifest.raster?.file ?? ''];
  if (recipe?.kind !== 'xyz-mosaic')
    throw new Error('Grand Canyon preview needs the terrain recipe');
  const scale = 8;
  const [originX, originY] = recipe.originPixel;
  const sourceWidth = recipe.width / scale;
  const sourceHeight = recipe.height / scale;
  const width = Math.ceil(sourceWidth);
  const height = Math.ceil(sourceHeight);
  const stepX = sourceWidth / width;
  const stepY = sourceHeight / height;
  // Convert output cell centres to source sample indices, where source pixel 0
  // has its centre at 0.5 in global pixel coordinates.
  const firstX = originX / scale + stepX / 2 - 0.5;
  const firstY = originY / scale + stepY / 2 - 0.5;
  const left = Math.floor(firstX);
  const top = Math.floor(firstY);
  const terrain = await fetchXyzMosaic(
    XYZ_PROVIDERS[recipe.provider],
    recipe.zoom - Math.log2(scale),
    [
      left,
      top,
      Math.ceil(firstX + (width - 1) * stepX) - left + 1,
      Math.ceil(firstY + (height - 1) * stepY) - top + 1
    ]
  );
  const elevations = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    const sourceY = firstY - top + row * stepY;
    const upper = Math.floor(sourceY);
    const lower = Math.ceil(sourceY);
    const verticalWeight = sourceY - upper;
    for (let column = 0; column < width; column++) {
      const sourceX = firstX - left + column * stepX;
      const start = Math.floor(sourceX);
      const end = Math.ceil(sourceX);
      const horizontalWeight = sourceX - start;
      const north = interpolate(
        readElevation(start, upper),
        readElevation(end, upper),
        horizontalWeight
      );
      const south = interpolate(
        readElevation(start, lower),
        readElevation(end, lower),
        horizontalWeight
      );
      elevations[row * width + column] = interpolate(north, south, verticalWeight);
    }
  }
  const pixels = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      const elevation = elevations[cell];
      const eastSlope = elevation - elevations[row * width + Math.max(0, column - 1)];
      const northSlope = elevation - elevations[Math.max(0, row - 1) * width + column];
      const shade = Math.max(-45, Math.min(45, (eastSlope + northSlope) * 0.35));
      const normalized = Math.max(0, Math.min(1, (elevation - 600) / 2100));
      pixels.set(
        [
          83 + 124 * normalized + shade,
          50 + 104 * normalized + shade,
          40 + 83 * normalized + shade,
          255
        ],
        cell * 4
      );
    }
  }
  return {width, height, pixels};

  function interpolate(start: number, end: number, fraction: number): number {
    return start + (end - start) * fraction;
  }

  function readElevation(column: number, row: number): number {
    const offset = (row * terrain.width + column) * 4;
    return decodeTerrariumElevation(
      terrain.pixels[offset],
      terrain.pixels[offset + 1],
      terrain.pixels[offset + 2]
    );
  }
}

/** Prepare the same terrain pixels requested by the normal Grand Canyon recipe. */
export async function rebuildCanyonTerrain(manifest: DatasetManifest): Promise<RgbaImage> {
  const recipe = manifest.remote?.[manifest.raster?.file ?? ''];
  if (recipe?.kind !== 'xyz-mosaic')
    throw new Error('Grand Canyon delivery needs the terrain recipe');
  const terrain = await fetchXyzMosaic(XYZ_PROVIDERS[recipe.provider], recipe.zoom, [
    ...recipe.originPixel,
    recipe.width,
    recipe.height
  ]);
  processTerrarium(terrain, recipe);
  return terrain;
}
