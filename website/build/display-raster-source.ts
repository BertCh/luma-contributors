// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import worldCoverManifest from '../../examples/deck/spatial-analysis-showcase/public/data/chicago-population-support/manifest.json';
import {readRangeGeoTiff} from './range-geotiff';
import ndviManifest from '../../examples/deck/spatial-analysis-showcase/public/data/ndvi-timeseries/manifest.json';
import {fetchSentinelItem} from '../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import {roundToEven} from '../src/gpu/data/sample-grid';
import {
  JULY_BANDS,
  REFLECTANCE_HEIGHT,
  REFLECTANCE_WIDTH,
  SEPTEMBER_BANDS,
  WORLDCOVER_WIDTH,
  WORLDCOVER_HEIGHT,
  WORLDCOVER_FRACTION_SIZE
} from '../src/gpu/data/display-raster-assets';
import {
  fetchDisplaySentinelScenes,
  FOCUSED_SENTINEL_DISPLAY,
  getSentinelDisplayGrid,
  readDisplaySentinelBands,
  sampleAlignedWindow
} from '../src/gpu/data/sentinel-display';

const EXCLUDED_CLASSES = new Set([0, 1, 3, 8, 9, 10, 11]);
const CONCURRENT_DATES = 3;
const SCENE = {before: 'S2B_10TFK_20210713_0_L2A', after: 'S2B_10TFK_20210921_0_L2A'};

export async function loadDeliveryNdvi(
  onProgress?: (completed: number, total: number) => void,
  focused = false
) {
  const grid = focused ? FOCUSED_SENTINEL_DISPLAY : getSentinelDisplayGrid(4);
  const cellCount = grid.width * grid.height;
  const dates = ndviManifest.properties.scenes;
  const stack = new Uint8Array(cellCount * dates.length);
  let completed = 0;
  for (let index = 0; index < dates.length; index += CONCURRENT_DATES) {
    await Promise.all(
      dates.slice(index, index + CONCURRENT_DATES).map(async ({scene}, offset) => {
        // The focused window is entirely inside tile 10TFK.
        const scenes = focused
          ? [await fetchSentinelItem(scene)]
          : await fetchDisplaySentinelScenes(scene);
        const [red, nearInfrared, classes] = await readDisplaySentinelBands(
          scenes,
          ['red', 'nir', 'scl'],
          grid
        );
        const start = (index + offset) * cellCount;
        for (let cell = 0; cell < cellCount; cell++) {
          const total = red[cell] + nearInfrared[cell];
          if (
            !red[cell] ||
            !nearInfrared[cell] ||
            total <= 100 ||
            EXCLUDED_CLASSES.has(classes[cell])
          )
            continue;
          const ndvi = (nearInfrared[cell] - red[cell]) / total;
          stack[start + cell] = Math.max(1, Math.min(255, roundToEven((ndvi + 1) * 127.5)));
        }
        onProgress?.(++completed, dates.length);
      })
    );
  }
  return stack;
}

export async function loadDeliveryFocusedNir() {
  const [nearInfrared] = await readDisplaySentinelBands(
    [await fetchSentinelItem(SCENE.before)],
    ['nir'],
    FOCUSED_SENTINEL_DISPLAY
  );
  return nearInfrared;
}

export async function loadDeliveryReflectance(scene: keyof typeof SCENE) {
  const grid = getSentinelDisplayGrid(2);
  const cellCount = REFLECTANCE_WIDTH * REFLECTANCE_HEIGHT;
  const bands = scene === 'before' ? JULY_BANDS : SEPTEMBER_BANDS;
  const scenes = await fetchDisplaySentinelScenes(SCENE[scene]);
  const reflectance = new Uint16Array(cellCount * bands.length);
  const samples = await readDisplaySentinelBands(scenes, bands, grid);
  samples.forEach((values, index) => reflectance.set(values, index * cellCount));
  return reflectance;
}

/** Package the native Hyde Park classes and a cell-aligned built-up fraction grid. */
export async function loadDeliveryWorldCover() {
  const {colOff: left, rowOff: top, width, height} = worldCoverManifest.properties.nativeWindow;
  if (width !== WORLDCOVER_WIDTH || height !== WORLDCOVER_HEIGHT) {
    throw new Error('ESA WorldCover: unexpected Hyde Park window dimensions');
  }
  const url = new URL(worldCoverManifest.properties.source);
  return readRangeGeoTiff('ESA WorldCover', url, async archive => {
    const image = await archive.getImage();
    const [classes] = await image.readRasters({
      window: [left, top, left + width, top + height],
      samples: [0],
      interleave: false
    });
    const size = WORLDCOVER_FRACTION_SIZE;
    const built = sampleAlignedWindow(
      Uint8Array.from(classes, value => (value === 50 ? 255 : 0)),
      {
        left: 0,
        top: 0,
        stepX: width / size,
        stepY: height / size,
        stride: width,
        noData: -1
      },
      {width: size, height: size},
      false,
      false
    );
    const output = new Uint8Array(classes.length + built.length);
    output.set(classes);
    output.set(built, classes.length);
    return output;
  });
}
