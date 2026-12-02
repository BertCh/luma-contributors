// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {SkyRasterGrid} from './sky-raster-validation';

const SKY_MODEL_LONG_SIDE = 512;
const SKY_MODEL_POOL_ALIGNMENT = 32;
const SKY_MODEL_MINIMUM_AXIS = 64;

/** Rigi's GPU inference grid keeps the floor-pooled checkpoint aligned at every stage. */
export function getDefaultSkyModelGrid({width, height}: SkyRasterGrid): SkyRasterGrid {
  const scale = SKY_MODEL_LONG_SIDE / Math.max(width, height);
  const roundAxis = (length: number) =>
    Math.max(
      SKY_MODEL_MINIMUM_AXIS,
      Math.round((length * scale) / SKY_MODEL_POOL_ALIGNMENT) * SKY_MODEL_POOL_ALIGNMENT
    );
  return {width: roundAxis(width), height: roundAxis(height)};
}
