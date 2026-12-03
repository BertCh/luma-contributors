// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EARTH_SEARCH} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/providers';
import {
  fetchSentinelItem,
  getSentinelAsset
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import type {StacItem} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/stac';
import {readRangeGeoTiff} from '../../../build/range-geotiff';
import {
  FOCUSED_SENTINEL_BOUNDS,
  FOCUSED_SENTINEL_HEIGHT,
  FOCUSED_SENTINEL_WIDTH,
  SENTINEL_DISPLAY_BOUNDS
} from './display-raster-assets';

type DisplayGrid = {
  bounds: readonly [west: number, south: number, east: number, north: number];
  width: number;
  height: number;
  cellSize: number;
};

/** Feather River and the Dixie Fire area, spanning four Sentinel tiles in EPSG:32610. */
export const SENTINEL_DISPLAY: DisplayGrid = {
  bounds: SENTINEL_DISPLAY_BOUNDS,
  width: 1640,
  height: 1400,
  cellSize: 80
};

export function getSentinelDisplayGrid(scale: number): DisplayGrid {
  return {
    ...SENTINEL_DISPLAY,
    width: SENTINEL_DISPLAY.width / scale,
    height: SENTINEL_DISPLAY.height / scale,
    cellSize: SENTINEL_DISPLAY.cellSize * scale
  };
}

export const FOCUSED_SENTINEL_DISPLAY: DisplayGrid = {
  bounds: FOCUSED_SENTINEL_BOUNDS,
  width: FOCUSED_SENTINEL_WIDTH,
  height: FOCUSED_SENTINEL_HEIGHT,
  cellSize: 20
};

const NO_NORTHWEST_SCENE = 'S2B_10TFK_20170902_0_L2A';

/** Neighboring acquisitions from the same overpass. The first date has no northwest granule. */
export async function fetchDisplaySentinelScenes(scene: string) {
  return Promise.all([
    scene === NO_NORTHWEST_SCENE ? undefined : fetchSentinelItem(scene.replace('10TFK', '10TFL')),
    fetchSentinelItem(scene.replace('10TFK', '10TGL')),
    fetchSentinelItem(scene),
    fetchSentinelItem(scene.replace('10TFK', '10TGK'))
  ]);
}

const SENTINEL_ARCHIVE = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com';
const SENTINEL_PATH =
  /^\/sentinel-s2-l2a-cogs\/\d{1,2}\/[A-Z]\/[A-Z]{2}\/\d{4}\/\d{1,2}\/[A-Z0-9_]+\/(?:B\d{2}A?|SCL)\.tif$/;

function getAssetGrid(item: StacItem, band: string) {
  const asset = getSentinelAsset(item, band);
  const url = new URL(asset.href);
  if (
    url.origin !== SENTINEL_ARCHIVE ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !SENTINEL_PATH.test(url.pathname) ||
    url.pathname.split('/').at(-2) !== item.id
  ) {
    throw new Error(`${EARTH_SEARCH.name}: unexpected Sentinel archive URL for ${item.id}/${band}`);
  }
  const transform = asset['proj:transform'];
  const shape = asset['proj:shape'];
  if (!Array.isArray(transform) || !Array.isArray(shape)) {
    throw new Error(`${EARTH_SEARCH.name} ${url}: missing projected COG grid`);
  }
  const [cellSize, rotationX, west, rotationY, rowStep, north] = transform;
  const [height, width] = shape;
  if (
    ![cellSize, west, north].every(Number.isFinite) ||
    !(cellSize > 0) ||
    rowStep !== -cellSize ||
    rotationX !== 0 ||
    rotationY !== 0 ||
    ![width, height].every(value => Number.isSafeInteger(value) && value > 0)
  ) {
    throw new Error(`${EARTH_SEARCH.name} ${url}: unsupported projected COG grid`);
  }
  return {url, cellSize, west, north, width, height};
}

/** Fill from each granule's actual footprint; all bands of a cell come from the same granule. */
export async function readDisplaySentinelBands(
  scenes: readonly (StacItem | undefined)[],
  bands: readonly string[],
  grid: DisplayGrid
) {
  const [west, , , north] = grid.bounds;
  const output = bands.map(() => new Uint16Array(grid.width * grid.height));
  const filled = new Uint8Array(grid.width * grid.height);
  for (const item of scenes) {
    if (!item) continue;
    const assetGrids = bands.map(band => getAssetGrid(item, band));
    const window = {
      left: Math.max(
        0,
        ...assetGrids.map(source => Math.ceil((source.west - west) / grid.cellSize - 0.5))
      ),
      top: Math.max(
        0,
        ...assetGrids.map(source => Math.ceil((north - source.north) / grid.cellSize - 0.5))
      ),
      right: Math.min(
        grid.width,
        ...assetGrids.map(source =>
          Math.ceil((source.west + source.width * source.cellSize - west) / grid.cellSize - 0.5)
        )
      ),
      bottom: Math.min(
        grid.height,
        ...assetGrids.map(source =>
          Math.ceil((north - source.north + source.height * source.cellSize) / grid.cellSize - 0.5)
        )
      )
    };
    const width = window.right - window.left;
    const height = window.bottom - window.top;
    if (width <= 0 || height <= 0) continue;
    const granule: DisplayGrid = {
      bounds: [
        west + window.left * grid.cellSize,
        north - window.bottom * grid.cellSize,
        west + window.right * grid.cellSize,
        north - window.top * grid.cellSize
      ],
      width,
      height,
      cellSize: grid.cellSize
    };
    // Decode at most two band windows concurrently per acquisition.
    const samples: Uint16Array[] = [];
    for (let index = 0; index < bands.length; index += 2) {
      samples.push(
        ...(await Promise.all(
          assetGrids
            .slice(index, index + 2)
            .map((source, offset) =>
              readBandWindow(source, bands[index + offset] === 'scl', granule)
            )
        ))
      );
    }
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const local = row * width + column;
        const destination = (row + window.top) * grid.width + column + window.left;
        if (filled[destination] || samples.some(values => values[local] === 0)) continue;
        filled[destination] = 1;
        for (let band = 0; band < bands.length; band++) {
          output[band][destination] = samples[band][local];
        }
      }
    }
  }
  return output;
}

async function readBandWindow(
  source: ReturnType<typeof getAssetGrid>,
  categorical: boolean,
  grid: DisplayGrid
) {
  const {url, cellSize, west, north, width, height} = source;
  return readRangeGeoTiff(EARTH_SEARCH.name, url, async archive => {
    const base = await archive.getImage();
    if (base.getWidth() !== width || base.getHeight() !== height) {
      throw new Error('STAC and TIFF dimensions differ');
    }
    const overview = Math.min(4, Math.floor(Math.log2(grid.cellSize / cellSize)));
    const image = await archive.getImage(overview);
    // The actual IFD dimensions account for overviews rounded up at the archive edges.
    const sourceWidth = image.getWidth();
    const sourceHeight = image.getHeight();
    const scaleX = sourceWidth / (width * cellSize);
    const scaleY = sourceHeight / (height * cellSize);
    const left = (grid.bounds[0] - west) * scaleX;
    const top = (north - grid.bounds[3]) * scaleY;
    const stepX = grid.cellSize * scaleX;
    const stepY = grid.cellSize * scaleY;
    const firstColumn = Math.max(0, Math.floor(left));
    const firstRow = Math.max(0, Math.floor(top));
    const lastColumn = Math.min(sourceWidth, Math.ceil(left + grid.width * stepX));
    const lastRow = Math.min(sourceHeight, Math.ceil(top + grid.height * stepY));
    const stride = lastColumn - firstColumn;
    const [samples] = await image.readRasters({
      window: [firstColumn, firstRow, lastColumn, lastRow],
      samples: [0],
      interleave: false
    });
    return sampleAlignedWindow(
      samples,
      {
        left: left - firstColumn,
        top: top - firstRow,
        stepX,
        stepY,
        stride,
        noData: base.getGDALNoData() ?? 0
      },
      grid,
      categorical
    );
  });
}

export function sampleAlignedWindow(
  samples: ArrayLike<number>,
  window: {left: number; top: number; stepX: number; stepY: number; stride: number; noData: number},
  grid: Pick<DisplayGrid, 'width' | 'height'>,
  categorical: boolean,
  excludeZero = true
) {
  const {left, top, stepX, stepY, stride, noData} = window;
  const sourceRows = samples.length / stride;
  const output = new Uint16Array(grid.width * grid.height);
  for (let row = 0; row < grid.height; row++) {
    const upper = top + row * stepY;
    const lower = upper + stepY;
    for (let column = 0; column < grid.width; column++) {
      const start = left + column * stepX;
      const end = start + stepX;
      const destination = row * grid.width + column;
      if (categorical) {
        const sourceColumn = Math.floor((start + end) / 2);
        const sourceRow = Math.floor((upper + lower) / 2);
        if (
          sourceColumn >= 0 &&
          sourceColumn < stride &&
          sourceRow >= 0 &&
          sourceRow < sourceRows
        ) {
          const value = samples[sourceRow * stride + sourceColumn];
          if (value !== noData) output[destination] = value;
        }
        continue;
      }
      let total = 0;
      let area = 0;
      for (
        let sourceRow = Math.max(0, Math.floor(upper));
        sourceRow < Math.min(sourceRows, lower);
        sourceRow++
      ) {
        const height = Math.min(lower, sourceRow + 1) - Math.max(upper, sourceRow);
        for (
          let sourceColumn = Math.max(0, Math.floor(start));
          sourceColumn < Math.min(stride, end);
          sourceColumn++
        ) {
          const value = samples[sourceRow * stride + sourceColumn];
          if (value === noData || (excludeZero && value === 0)) continue;
          const weight = height * (Math.min(end, sourceColumn + 1) - Math.max(start, sourceColumn));
          total += value * weight;
          area += weight;
        }
      }
      if (area) output[destination] = Math.round(total / area);
    }
  }
  return output;
}
