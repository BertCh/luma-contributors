// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

/** Pixel classes after anchoring, in the same order as the Rigi depth split. */
export const GPU_DEPTH_TERRAIN_PIXEL_CLASS = {
  Sky: 0,
  Terrain: 1,
  Object: 2,
  Far: 3,
  Unknown: 4
} as const;
