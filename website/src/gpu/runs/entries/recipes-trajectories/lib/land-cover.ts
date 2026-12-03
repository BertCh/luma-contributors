// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DISPLAY_RASTERS,
  WORLDCOVER_FRACTION_SIZE,
  WORLDCOVER_HEIGHT,
  WORLDCOVER_WIDTH
} from '../../../../data/display-raster-assets';
import {fetchDisplayRaster} from '../../../../data/display-raster-fetch';

export type LandCoverSampler = (x: number, y: number) => number;

function sample(values: Uint8Array, width: number, height: number, x: number, y: number): number {
  const column = Math.max(0, Math.min(width - 1, Math.floor(x * width)));
  const row = Math.max(0, Math.min(height - 1, Math.floor((1 - y) * height)));
  return values[row * width + column];
}

export async function prepareLandCover() {
  const classCount = WORLDCOVER_WIDTH * WORLDCOVER_HEIGHT;
  const fractionSize = WORLDCOVER_FRACTION_SIZE;
  const data = await fetchDisplayRaster(
    DISPLAY_RASTERS.worldcover.data,
    classCount + fractionSize ** 2
  );
  const classes = new Uint8Array(data, 0, classCount);
  const built = new Uint8Array(data, classCount);
  return {
    getCoverClass: (x: number, y: number) =>
      sample(classes, WORLDCOVER_WIDTH, WORLDCOVER_HEIGHT, x, y),
    getBuiltFraction: (x: number, y: number) =>
      sample(built, fractionSize, fractionSize, x, y) / 255
  };
}
