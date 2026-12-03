// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DISPLAY_RASTER_PATH = 'data/display';
export const DISPLAY_RASTERS = {
  canyon: {preview: 'grand-canyon-preview.png'},
  reflectance: {preview: 'feather-river-preview.png', data: 'feather-river-july-v1.bin.gz'},
  burnRatio: {data: 'feather-river-september-v1.bin.gz'},
  focusedNir: {data: 'feather-river-nir-20m.bin.gz'},
  focusedNdvi: {data: 'dixie-ndvi-20m.bin.gz'},
  ndvi: {preview: 'dixie-ndvi-preview.png', data: 'dixie-ndvi-v1.bin.gz'},
  worldcover: {data: 'hyde-park-worldcover.bin.gz'},
  wind: {preview: 'helene-wind-preview.png'}
} as const;

export const WORLDCOVER_WIDTH = 578;
export const WORLDCOVER_HEIGHT = 432;
export const WORLDCOVER_FRACTION_SIZE = 64;

export const SENTINEL_DISPLAY_BOUNDS = [604800, 4416000, 736000, 4528000] as const;
/** A 12.8 × 7.2 km canvas-shaped window around the Dixie Fire study area. */
export const FOCUSED_SENTINEL_BOUNDS = [663900, 4444940, 676700, 4452140] as const;
export const FOCUSED_SENTINEL_WIDTH = 640;
export const FOCUSED_SENTINEL_HEIGHT = 360;

export const REFLECTANCE_WIDTH = 820;
export const REFLECTANCE_HEIGHT = 700;
export const NDVI_WIDTH = 410;
export const NDVI_HEIGHT = 350;
export const JULY_BANDS = ['blue', 'green', 'red', 'nir', 'swir16', 'swir22', 'scl'] as const;
export const SEPTEMBER_BANDS = ['nir', 'swir22', 'scl'] as const;

export type DisplayRasterSource = keyof typeof DISPLAY_RASTERS;

export function getDisplayRasterRecord(source: DisplayRasterSource): string {
  return `${source}-assets.json`;
}
