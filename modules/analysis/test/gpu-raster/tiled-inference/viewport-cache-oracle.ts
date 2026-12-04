// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';

export const VIEWPORT_SCENE_WIDTH = 14;
const VIEWPORT_SCENE_HEIGHT = 4;
export const VIEWPORT_TILE_WIDTH = 6;
export const VIEWPORT_TILE_HEIGHT = 4;
export const VIEWPORT_TILE_CELL_COUNT = VIEWPORT_TILE_WIDTH * VIEWPORT_TILE_HEIGHT;
export const VIEWPORT_INVALID_SAMPLE = 42;
export const FIRST_TILE = [0, 0, 6, 4] as const;
export const SECOND_TILE = [4, 0, 10, 4] as const;

export const VIEWPORT_LEVELS = [0, 1].map(level => ({
  grid: {
    width: VIEWPORT_SCENE_WIDTH,
    height: VIEWPORT_SCENE_HEIGHT,
    affine: [10 * (level + 1), 0, 200, 0, -10 * (level + 1), 300] as const,
    pixelInterpretation: 'area' as const,
    level
  },
  tileWidth: VIEWPORT_TILE_WIDTH,
  tileHeight: VIEWPORT_TILE_HEIGHT,
  halo: 1,
  inputRevision: 0
}));

export const VIEWPORT_EDIT = [0, 0, 1, 1] as const;
export const VIEWPORT_STEPS = [
  {level: 0, outputBounds: [0, 0, 4, 4], expectedTiles: [FIRST_TILE], evaluations: 1},
  {level: 0, outputBounds: [5, 0, 7, 4], expectedTiles: [FIRST_TILE, SECOND_TILE], evaluations: 1},
  {level: 1, outputBounds: [5, 0, 7, 4], expectedTiles: [FIRST_TILE, SECOND_TILE], evaluations: 2},
  {
    level: 0,
    outputBounds: [5, 0, 7, 4],
    expectedTiles: [FIRST_TILE, SECOND_TILE],
    evaluations: 1,
    edit: VIEWPORT_EDIT
  },
  {level: 0, outputBounds: [0, 0, 4, 4], expectedTiles: [FIRST_TILE], evaluations: 0},
  {level: 1, outputBounds: [5, 0, 7, 4], expectedTiles: [FIRST_TILE, SECOND_TILE], evaluations: 0}
] as const;

export function createViewportSources() {
  return VIEWPORT_LEVELS.map(({grid}) =>
    Uint32Array.from(
      {length: grid.width * grid.height},
      (_, index) => 10 + 100 * grid.level + index
    )
  );
}

/** The encoder's two planes store each sample relative to the tile origin and the origin value. */
export function evaluateViewportTileOnCPU(
  source: Uint32Array,
  bounds: GPURasterPixelBounds,
  headBias = 0
) {
  const [left, top, right, bottom] = bounds;
  const cellCount = (right - left) * (bottom - top);
  const first = source[top * VIEWPORT_SCENE_WIDTH + left];
  const prediction = new Float32Array(cellCount);
  const embedding = new Float32Array(2 * cellCount);
  const validity = new Uint32Array(cellCount);
  const predictionWords = new Uint32Array(prediction.buffer);
  let index = 0;
  for (let row = top; row < bottom; row++) {
    for (let column = left; column < right; column++) {
      const value = source[row * VIEWPORT_SCENE_WIDTH + column];
      // The head computes (value - first) + 2 * first + bias.
      prediction[index] = index === 1 ? -0 : value + first + headBias;
      embedding[index] = value - first;
      embedding[cellCount + index] = first;
      if (index === 2 || value === VIEWPORT_INVALID_SAMPLE) {
        // Set the exact missing-value word without a JavaScript NaN round trip.
        predictionWords[index] = 0x7fc00023;
      } else {
        validity[index] = 7;
      }
      index++;
    }
  }
  return {prediction: predictionWords, embedding: new Uint32Array(embedding.buffer), validity};
}
