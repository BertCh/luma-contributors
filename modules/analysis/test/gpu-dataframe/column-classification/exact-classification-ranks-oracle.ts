// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ExactProbability = readonly [numerator: bigint, denominator: bigint];

export const RANK_BOUNDARY_COUNTS = [16_777_215, 16_777_216, 16_777_217] as const;

function getFloat32LatticeIndex(word: number): bigint {
  const exponent = word >>> 23;
  const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  return BigInt(significand) << BigInt(Math.max(exponent, 1) - 1);
}

/** Bracket a rational on the ordered binary32 lattice, then compare exact distances. */
export function getNearestFloat32ProbabilityWord([numerator, denominator]: ExactProbability) {
  const scaled = numerator << 149n;
  let lower = 0;
  let upper = 0x3f800000;
  while (upper - lower > 1) {
    const middle = Math.floor((lower + upper) / 2);
    if (getFloat32LatticeIndex(middle) * denominator <= scaled) lower = middle;
    else upper = middle;
  }
  const lowerDistance = scaled - getFloat32LatticeIndex(lower) * denominator;
  const upperDistance = getFloat32LatticeIndex(upper) * denominator - scaled;
  return lowerDistance < upperDistance || (lowerDistance === upperDistance && lower % 2 === 0)
    ? lower
    : upper;
}

export function getQuantileRankOracle(count: number, [numerator, denominator]: ExactProbability) {
  const dividend = BigInt(count - 1) * numerator;
  const fractionWord = getNearestFloat32ProbabilityWord([dividend % denominator, denominator]);
  return {
    lower: Number(dividend / denominator),
    fraction: new Float32Array(Uint32Array.of(fractionWord).buffer)[0]
  };
}

export function getFilterRanksOracle(count: number, [numerator, denominator]: ExactProbability) {
  const dividend = BigInt(count) * numerator;
  return [
    Math.min(count - 1, Number(dividend / denominator)),
    Math.max(0, Number((dividend + denominator - 1n) / denominator) - 1)
  ];
}

/** Read a sorted order statistic from a fixture with repeated values and no row allocations. */
export function getRepeatedValue(rank: number, runs: readonly (readonly [number, number])[]) {
  for (const [value, frequency] of runs) {
    if (rank < frequency) return value;
    rank -= frequency;
  }
  throw new Error('Rank exceeded the fixture population');
}

export function getLegacyClassBreaksOracle(sorted: readonly number[], classCount: number) {
  const inner = Array.from({length: classCount - 1}, (_, index) => {
    const height = Math.fround((sorted.length - 1) * Math.fround((index + 1) / classCount));
    const lower = Math.floor(height);
    return Math.fround(
      sorted[lower] +
        Math.fround(Math.fround(sorted[lower + 1] - sorted[lower]) * (height - lower))
    );
  });
  return Float32Array.of(sorted[0], ...inner, sorted[sorted.length - 1]);
}

export function getFloatWords(values: Float32Array) {
  return Array.from(new Uint32Array(values.buffer, values.byteOffset, values.length));
}
