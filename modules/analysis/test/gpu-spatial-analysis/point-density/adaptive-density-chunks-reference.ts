// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];

export const ADAPTIVE_CHUNK_SCENE = {
  bounds: [0, 0, 8, 2],
  positions: [
    [1, 0.5],
    [2, 1.5],
    [1, 0.5],
    [1, 0.5],
    [7, 1.5],
    [5, 0.5],
    [9, 0.5],
    [NaN, 1],
    [1, 0.5]
  ],
  weights: [2, 1, 3, 64, 4, -3, 32, 8, 0],
  mask: [1, 2, 7, 0, 1, 1, 1, 1, 1],
  centers: [
    [1, 0.5],
    [3, 0.5],
    [5, 0.5],
    [7, 0.5],
    [1, 1.5],
    [3, 1.5],
    [5, 1.5],
    [7, 1.5]
  ],
  chunkLengths: [2, 0, 1, 6],
  bandwidth: 1,
  sensitivity: 0.5,
  factorLimit: 1.125,
  probability: true
} as const;

/** Independent binary64 evaluation of the truncated, two-dimensional Gaussian. */
function gaussian(distance: number, bandwidth: number): number {
  const standardizedDistance = distance / bandwidth;
  return standardizedDistance < 5
    ? Math.exp(-(standardizedDistance ** 2) / 2) / (2 * Math.PI * bandwidth ** 2)
    : 0;
}

function distance(left: Point, right: Point): number {
  return Math.hypot(left[0] - right[0], left[1] - right[1]);
}

/**
 * Direct Gaussian evaluation across the entire input, with no grid, storage layout or chunks.
 * Geometric scaling uses the weighted product for this small, well-conditioned fixture.
 */
export function computeAdaptiveGaussianReference(scene: {
  positions: readonly Point[];
  weights?: readonly number[];
  mask?: readonly number[];
  centers: readonly Point[];
  bounds: readonly [number, number, number, number];
  bandwidth: number;
  sensitivity: number;
  factorLimit: number;
  probability: boolean;
}) {
  const {positions, weights, mask, centers, bounds, sensitivity, factorLimit} = scene;
  const bandwidth = Math.fround(scene.bandwidth);
  const eligible = positions.flatMap((position, row) => {
    const [horizontal, vertical] = position;
    const weight = weights?.[row] ?? 1;
    return (mask?.[row] ?? 1) !== 0 &&
      Number.isFinite(weight) &&
      weight > 0 &&
      horizontal >= bounds[0] &&
      horizontal <= bounds[2] &&
      vertical >= bounds[1] &&
      vertical <= bounds[3]
      ? [{position, row, weight}]
      : [];
  });
  const weightSum = eligible.reduce((total, point) => total + point.weight, 0);
  const pilotDensities = positions.map(() => 0);
  const pointBandwidths = positions.map(() => 0);
  // The chunked Gaussian route checks the encoded extrema of the clamped bandwidth.
  const smallestBandwidth = Math.fround(bandwidth * Math.fround(1 / factorLimit));
  const largestRadius = Math.fround(5 * Math.fround(bandwidth * factorLimit));
  const validParameters =
    smallestBandwidth >= 2 ** -63 &&
    largestRadius < 2 ** 64 &&
    sensitivity >= 0 &&
    sensitivity <= 1;
  if (validParameters) {
    for (const query of eligible) {
      pilotDensities[query.row] = eligible.reduce(
        (total, source) =>
          total + source.weight * gaussian(distance(query.position, source.position), bandwidth),
        0
      );
    }
    const geometricMean = eligible.reduce(
      (product, point) => product * pilotDensities[point.row] ** (point.weight / weightSum),
      1
    );
    for (const point of eligible) {
      const factor = (geometricMean / pilotDensities[point.row]) ** sensitivity;
      pointBandwidths[point.row] =
        bandwidth * Math.max(1 / factorLimit, Math.min(factorLimit, factor));
    }
  }
  const values = centers.map(center => {
    if (!validParameters || (scene.probability && weightSum === 0)) return NaN;
    const density = eligible.reduce(
      (total, point) =>
        total +
        point.weight * gaussian(distance(center, point.position), pointBandwidths[point.row]),
      0
    );
    return scene.probability ? density / weightSum : density;
  });
  return {values, weightSum, pilotDensities, pointBandwidths};
}
