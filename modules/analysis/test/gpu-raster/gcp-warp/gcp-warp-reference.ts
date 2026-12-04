// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const GROUND_ORIGIN_X = 400_000_000;
export const GROUND_ORIGIN_Y = 500_000_000;
export const SOURCE_WIDTH = 5;
export const SOURCE_HEIGHT = 4;

// Ground offsets are (2*column + row, -column - 2*row), using image corner coordinates.
// The withheld pair is kept out of the fit and checked separately.
export const CONTROL_POINTS = [
  {image: [0, 0], ground: [GROUND_ORIGIN_X, GROUND_ORIGIN_Y]},
  {image: [4, 0], ground: [GROUND_ORIGIN_X + 8, GROUND_ORIGIN_Y - 4]},
  {image: [0, 4], ground: [GROUND_ORIGIN_X + 4, GROUND_ORIGIN_Y - 8]},
  {image: [4, 4], ground: [GROUND_ORIGIN_X + 12, GROUND_ORIGIN_Y - 12]}
] as const;
export const WITHHELD_CONTROL = {
  image: [2.5, 1.5],
  ground: [GROUND_ORIGIN_X + 6.5, GROUND_ORIGIN_Y - 5.5]
} as const;

export const DESTINATION_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [1.5, 0, GROUND_ORIGIN_X + 4.75, 0, -1.5, GROUND_ORIGIN_Y - 4.5],
  pixelInterpretation: 'area'
};

/** Evaluate the discrete source grid, or its exact bilinear interpolant inside its support. */
export function sampleSourceSurface(column: number, row: number): number {
  return 100 + 3 * column + 11 * row + 2 * column * row;
}

export function makeSourceValues(): Float32Array {
  return Float32Array.from({length: SOURCE_WIDTH * SOURCE_HEIGHT}, (_, index) =>
    sampleSourceSurface(index % SOURCE_WIDTH, Math.floor(index / SOURCE_WIDTH))
  );
}

/** Invert the known fixture geometry independently of the fit and the GPU affine packer. */
export function getShearedWarpReference(method: 'bilinear' | 'nearest'): number[] {
  return Array.from({length: 6}, (_, index) => {
    const groundX = 5.5 + 1.5 * (index % 3);
    const groundY = -5.25 - 1.5 * Math.floor(index / 3);
    const column = (2 * groundX + groundY) / 3 - 0.5;
    const row = (-groundX - 2 * groundY) / 3 - 0.5;
    return method === 'nearest'
      ? sampleSourceSurface(Math.round(column), Math.round(row))
      : sampleSourceSurface(column, row);
  });
}

/** Hand-derived nearest fixture checked by the optional GDAL order-one oracle script. */
export const ORDER_ONE_NEAREST = [116, 121, 109, 129, 136, 126];
