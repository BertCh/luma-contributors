// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RgbaImage} from './image';

export function decodeTerrariumElevation(red: number, green: number, blue: number): number {
  return red * 256 + green + blue / 256 - 32768;
}

/** NumPy rounds exact half steps to even, including for negative elevations. */
export function quantiseTerrariumElevation(height: number, step: number): number {
  const scaled = height / step;
  const lower = Math.floor(scaled);
  const fraction = scaled - lower;
  return (fraction > 0.5 || (fraction === 0.5 && lower % 2 !== 0) ? lower + 1 : lower) * step;
}

type TerrainProcessing = {
  quantisation?: number;
  spikeThreshold?: number;
  /** Replace elevations at or below this threshold with the given no-data elevation. */
  water?: {threshold: number; noData: number};
};

/** Applies the builders' quantisation, optional edge-padded median repair, and water mask. */
export function processTerrarium(image: RgbaImage, processing: TerrainProcessing): void {
  const {quantisation, spikeThreshold, water} = processing;
  if (quantisation === undefined && spikeThreshold === undefined && !water) return;
  const {pixels, width, height} = image;
  const elevations = new Float32Array(width * height);
  for (let index = 0; index < elevations.length; index++) {
    const pixel = index * 4;
    const elevation = decodeTerrariumElevation(pixels[pixel], pixels[pixel + 1], pixels[pixel + 2]);
    elevations[index] =
      quantisation === undefined ? elevation : quantiseTerrariumElevation(elevation, quantisation);
  }

  const neighbours = new Float32Array(9);
  for (let index = 0; index < elevations.length; index++) {
    let elevation = elevations[index];
    if (spikeThreshold !== undefined) {
      const column = index % width;
      const row = Math.floor(index / width);
      let neighbour = 0;
      for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
        const sourceRow = Math.max(0, Math.min(height - 1, row + rowOffset));
        for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
          const sourceColumn = Math.max(0, Math.min(width - 1, column + columnOffset));
          neighbours[neighbour++] = elevations[sourceRow * width + sourceColumn];
        }
      }
      const median = neighbours.sort()[4];
      if (Math.abs(elevation - median) > spikeThreshold) elevation = median;
    }
    if (water && elevation <= water.threshold) elevation = water.noData;

    // Manifest parameters are multiples of a Terrarium channel unit (1/256 m).
    const encoded = (elevation + 32768) * 256;
    const pixel = index * 4;
    pixels[pixel] = (encoded >>> 16) & 255;
    pixels[pixel + 1] = (encoded >>> 8) & 255;
    pixels[pixel + 2] = encoded & 255;
  }
}
