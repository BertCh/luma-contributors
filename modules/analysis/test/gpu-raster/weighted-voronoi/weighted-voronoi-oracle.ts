// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUWeightedVoronoiFieldMetric} from '../../../src/raster-analysis/weighted-voronoi/gpu-weighted-voronoi-field';

export type WeightedVoronoiScene = {
  grid: GPURasterMetadata;
  localOrigin?: readonly [number, number];
  positions: Float32Array;
  weights: Float32Array;
  mask?: Uint32Array;
  metric: GPUWeightedVoronoiFieldMetric;
};

const MISSING_SEED = 0xffffffff;

/** Float64 global brute force over cell centers and input rows. Uses no tile or flooding logic. */
export function computeWeightedVoronoiOnCPU({
  grid,
  localOrigin = [0, 0],
  positions,
  weights,
  mask,
  metric
}: WeightedVoronoiScene) {
  const count = grid.width * grid.height;
  const allocation = new Uint32Array(count).fill(MISSING_SEED);
  const distances = new Float32Array(count).fill(NaN);
  const validity = new Uint32Array(count);
  const cellCount = new Uint32Array(weights.length);
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;

  for (let cell = 0; cell < count; cell++) {
    if (mask?.[cell] === 0) continue;
    const column = (cell % grid.width) + shift;
    const row = Math.floor(cell / grid.width) + shift;
    const worldX = originX - localOrigin[0] + columnX * column + rowX * row;
    const worldY = originY - localOrigin[1] + columnY * column + rowY * row;
    let bestScore = Infinity;
    for (let seed = 0; seed < weights.length; seed++) {
      const seedX = positions[2 * seed];
      const seedY = positions[2 * seed + 1];
      const weight = weights[seed];
      if (
        ![seedX, seedY, weight].every(Number.isFinite) ||
        Math.max(Math.abs(seedX), Math.abs(seedY)) > 2 ** 40 ||
        (metric === 'multiplicative' ? weight <= 0 : Math.abs(weight) > 2 ** 80)
      )
        continue;
      const deltaX = worldX - seedX;
      const deltaY = worldY - seedY;
      const distance = Math.hypot(deltaX, deltaY);
      const score =
        metric === 'additive'
          ? distance - weight
          : metric === 'multiplicative'
            ? distance / weight
            : deltaX ** 2 + deltaY ** 2 - weight;
      // Ascending order with strict comparison preserves the first row on a tie.
      if (score < bestScore) {
        bestScore = score;
        allocation[cell] = seed;
      }
    }
    const winner = allocation[cell];
    if (winner !== MISSING_SEED) {
      validity[cell] = 1;
      distances[cell] = bestScore;
      cellCount[winner]++;
    }
  }
  return {allocation, distances, validity, cellCount};
}

export const TIED_SEEDS: WeightedVoronoiScene = {
  grid: {width: 5, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
  positions: Float32Array.of(0, 0, 4, 0),
  weights: Float32Array.of(1, 1),
  metric: 'additive'
};

export const DISCONNECTED_SEEDS: WeightedVoronoiScene = {
  grid: {...TIED_SEEDS.grid, width: 17},
  positions: Float32Array.of(15, 0, 3, 0, 9, 0, 12, 0),
  weights: Float32Array.of(8, 1, 0, -1),
  metric: 'multiplicative'
};

export const SHEARED_GRID: WeightedVoronoiScene = {
  grid: {
    width: 11,
    height: 9,
    affine: [2, 1, 300000005, 1, -3, 700000002],
    pixelInterpretation: 'area'
  },
  localOrigin: [300000000, 700000000],
  // Seed 0 is outside the raster, but wins (0, 0) with score 32 - 50 = -18.
  positions: Float32Array.of(2.5, -3, 8.5, -3, 24, -5, NaN, 1),
  weights: Float32Array.of(50, -1, 15, 9999),
  mask: Uint32Array.from({length: 99}, (_, cell) => (cell % 7 === 1 ? 0 : 9)),
  metric: 'power'
};
