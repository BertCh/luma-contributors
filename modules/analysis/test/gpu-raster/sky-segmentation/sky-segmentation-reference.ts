// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {guidedCoefficientsOnCPU, windowPixels} from './guided-filter-reference';
import {
  networkOnCPU,
  type ReferenceGrid,
  type ReferenceModel,
  resampleOnCPU
} from './u2netp-reference';

export function skylineOnCPU(grid: ReferenceGrid, pixels: Float64Array) {
  const {width, height} = grid;
  const rows = new Float64Array(width).fill(NaN);
  for (let column = 0; column < width; column++) {
    for (let row = 1; row < height; row++) {
      const above = pixels[(row - 1) * width + column];
      const below = pixels[row * width + column];
      if (Number.isFinite(above) && Number.isFinite(below) && above >= 0.5 && below < 0.5) {
        const fraction = (above - 0.5) / (above - below);
        rows[column] = row - 0.5 + fraction;
        break;
      }
    }
  }
  return rows;
}

export function skySegmentationOnCPU(
  model: ReferenceModel,
  grid: ReferenceGrid,
  modelSize: ReferenceGrid,
  image: Uint32Array,
  radius: number,
  epsilon: number
) {
  const colours = [0, 8, 16].map(shift =>
    Float64Array.from(image, word => ((word >>> shift) & 255) / 255)
  );
  const modelGuide = colours.map(colour => resampleOnCPU(colour, grid, modelSize));
  const means = [0.485, 0.456, 0.406];
  const deviations = [0.229, 0.224, 0.225];
  const normalized = modelGuide.map((band, channel) =>
    band.map(value => (value - means[channel]) / deviations[channel])
  );
  const modelProbability = networkOnCPU(model, modelSize, normalized);
  const raw = resampleOnCPU(modelProbability, modelSize, grid);
  const coefficients = guidedCoefficientsOnCPU(
    modelSize,
    modelGuide,
    modelProbability,
    radius,
    epsilon
  ).map(band => resampleOnCPU(band, modelSize, grid));
  const band = modelProbability.map((value, index) => {
    const neighborhood = windowPixels(modelSize, 3, index).map(pixel => modelProbability[pixel]);
    return Number(
      (value > 0.05 && value < 0.95) ||
        (Math.min(...neighborhood) < 0.5 && Math.max(...neighborhood) > 0.5)
    );
  });
  const bandAverage = band.map((_, index) => {
    const pixels = windowPixels(modelSize, 1, index);
    return pixels.reduce((sum, pixel) => sum + band[pixel], 0) / pixels.length;
  });
  const blend = resampleOnCPU(bandAverage, modelSize, grid);
  const refined = raw.map((value, pixel) => {
    const prediction = colours.reduce(
      (sum, colour, channel) => sum + colour[pixel] * coefficients[channel][pixel],
      coefficients[3][pixel]
    );
    return value * (1 - blend[pixel]) + Math.min(1, Math.max(0, prediction)) * blend[pixel];
  });
  return {
    raw,
    refined,
    mask: Uint32Array.from(refined, value => Number(value >= 0.5)),
    skyline: skylineOnCPU(grid, refined)
  };
}
