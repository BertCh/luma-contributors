// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const POPULATION_SQUARES_BLOCK_SIZE = 4096;

export function createPopulationSquaresFixtures() {
  const blockSize = POPULATION_SQUARES_BLOCK_SIZE;
  const acrossBlocks = new Float32Array(blockSize + 3).fill(NaN);
  const endpoint = 2 ** 63;
  acrossBlocks.set([-endpoint, endpoint], 0);
  acrossBlocks.set([-endpoint, endpoint, 2 ** 127], blockSize);
  const mask = new Uint32Array(acrossBlocks.length).fill(1);
  mask[blockSize + 2] = 0;
  const secondBlock = new Float32Array(blockSize + 2).fill(NaN);
  secondBlock.set([-1, 1], 0);
  secondBlock.set([-(2 ** 64), 2 ** 64], blockSize);
  const offset = 2 ** 86;
  const unit = 2 ** 63;

  return {
    individualSquare: {values: Float32Array.of(0, 0, 0, 2 ** 65), sliceCount: 1},
    blockSum: {
      values: Float32Array.of(0, 1, 2, 3, 4, 5).map(value => value * 2 ** 62),
      sliceCount: 2
    },
    finalSum: {values: acrossBlocks, sliceCount: 1, mask},
    secondBlock: {values: secondBlock, sliceCount: 1},
    residualCorrection: {
      values: Float32Array.of(offset, offset, offset, offset + 3 * unit),
      sliceCount: 1
    }
  };
}

/** Ten observations that accumulate in only the first two lanes of the same square block. */
export function createPopulationSquaresRoundingBoundary() {
  const laneCount = 256;
  const radius = 2 ** 64;
  const previousRadius = radius * (1 - 2 ** -24);
  const values = new Float32Array(4 * laneCount + 2).fill(NaN);
  for (let pair = 0; pair < 5; pair++) {
    const magnitude = pair < 2 ? radius : previousRadius;
    values.set([magnitude, -magnitude], pair * laneCount);
  }
  return {values, sliceCount: 1};
}

/** Binary64 population moments and Gi* for radius zero and no temporal neighbors. */
export function computePopulationSquaresReference(
  values: Float32Array,
  sliceCount: number,
  mask?: Uint32Array
) {
  const included = Array.from(values, (value, bin) =>
    mask && mask[Math.floor(bin / sliceCount)] === 0 ? NaN : value
  );
  const observations = included.filter(Number.isFinite);
  const count = observations.length;
  const mean = observations.reduce((sum, value) => sum + value, 0) / Math.max(count, 1);
  const squares = observations.map(value => (value - mean) ** 2);
  const variance = squares.reduce((sum, square) => sum + square, 0) / Math.max(count, 1);
  const deviation = Math.sqrt(variance);
  return {
    squares,
    globalStatistics: [count, mean, variance, deviation],
    includedCount: [count],
    // For one unit focal weight, the Gi* weight-spread factor is (n - 1) / (n - 1).
    scores: included.map(value =>
      count >= 2 && deviation > 0 && Number.isFinite(value) ? (value - mean) / deviation : NaN
    )
  };
}
