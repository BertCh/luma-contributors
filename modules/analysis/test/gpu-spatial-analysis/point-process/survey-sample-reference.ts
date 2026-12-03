// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';

export function getSurveyRolePhaseForTest(stratum: number, count: number, seed: number): number {
  const firstAcceptedWord = 2 ** 32 % count;
  for (let attempt = 0; attempt < 128; attempt++) {
    const [word] = getPhilox4x32(
      [stratum, 0x40000000 + attempt, 0, 0],
      [seed, PHILOX_PURPOSES.spatialBalancedSampling.id]
    );
    if (word >= firstAcceptedWord) return word % count;
  }
  throw new Error('Fixture seed exhausted role phases');
}

/**
 * Reference reverse hierarchical order, given the sampled pool already in ascending order.
 * For each site, enumerate the padded ranks mapping to it and keep the first digit-reversed
 * visit. Sorting these visit keys is independent of the GPU's traversal and visited bitset.
 */
export function orderSurveyPoolOnCPU(hierarchicalRows: readonly number[]): number[] {
  const count = hierarchicalRows.length;
  if (count <= 1) return [...hierarchicalRows];
  const width = Math.ceil(Math.log(count) / Math.log(4));
  const paddedCount = 4 ** width;
  return hierarchicalRows
    .map((row, rank) => {
      let earliest = paddedCount;
      for (
        let paddedRank = Math.ceil((rank * paddedCount) / count);
        paddedRank < Math.ceil(((rank + 1) * paddedCount) / count);
        paddedRank++
      ) {
        const reversedDigits = paddedRank.toString(4).padStart(width, '0').split('').reverse();
        earliest = Math.min(earliest, Number.parseInt(reversedDigits.join(''), 4));
      }
      return {row, earliest};
    })
    .sort((first, second) => first.earliest - second.earliest)
    .map(record => record.row);
}

export function resolveSurveyPoolOnCPU(
  hierarchicalRows: readonly number[],
  sampleCount: number,
  mask?: Uint32Array,
  rolePhase = 0
) {
  const ordered = orderSurveyPoolOnCPU([
    ...hierarchicalRows.slice(rolePhase),
    ...hierarchicalRows.slice(0, rolePhase)
  ]);
  const selected = ordered
    .filter(row => mask === undefined || mask[row] !== 0)
    .slice(0, sampleCount);
  return {
    sourceRows: [...selected, ...new Array<number>(sampleCount - selected.length).fill(0xffffffff)],
    oversampleRows: ordered.slice(sampleCount),
    status: [selected.length, selected.length === sampleCount ? 0 : 3]
  };
}

/**
 * Float64 oracle for Stevens–Olsen local variance. Sort pairs by direct Euclidean distance
 * and project alternately onto the affine row-sum and column-sum constraints. In exact
 * arithmetic alternating orthogonal projections onto two intersecting affine subspaces
 * converge to their minimum-distance solution, independently of the GPU Laplacian solve.
 */
export function estimateSurveyVarianceOnCPU(
  positions: Float32Array,
  values: Float32Array,
  probabilities: Float32Array
): number {
  const rows = Array.from(probabilities.keys());
  const weightedResponses = rows.map(row => values[row] / probabilities[row]);
  if (
    rows.some(
      row =>
        !Number.isFinite(positions[2 * row]) ||
        !Number.isFinite(positions[2 * row + 1]) ||
        !(probabilities[row] >= 2 ** -126 && probabilities[row] <= 1) ||
        !Number.isFinite(Math.fround(weightedResponses[row]))
    )
  ) {
    return NaN;
  }
  if (probabilities.every(probability => probability === 1)) return 0;
  if (rows.length < 4) return NaN;
  const nearest = rows.map(center => {
    const distances = rows.map(row =>
      Math.hypot(
        positions[2 * row] - positions[2 * center],
        positions[2 * row + 1] - positions[2 * center + 1]
      )
    );
    return [...rows].sort((first, second) => {
      if (first === second) return 0;
      if (first === center || second === center) return first === center ? -1 : 1;
      return distances[first] - distances[second] || first - second;
    });
  });
  const neighborhoods = nearest.map((ranked, center) =>
    ranked.filter((row, rank) => rank < 4 || nearest[row].slice(0, 4).includes(center))
  );
  const weights = neighborhoods.map(neighborhood => {
    const prior = neighborhood.map(
      (row, rank) => (neighborhood.length - rank) / probabilities[row]
    );
    const divisor = prior.reduce((total, weight) => total + weight, 0);
    return prior.map(weight => weight / divisor);
  });
  const columnLocations = rows.map(column =>
    neighborhoods.flatMap((neighborhood, row) => {
      const offset = neighborhood.indexOf(column);
      return offset < 0 ? [] : [{row, offset}];
    })
  );
  let converged = false;
  for (let sweep = 0; sweep < 10000; sweep++) {
    let largestError = 0;
    for (const rowWeights of weights) {
      const deficit = 1 - rowWeights.reduce((total, weight) => total + weight, 0);
      largestError = Math.max(largestError, Math.abs(deficit));
      rowWeights.forEach((weight, index) => {
        rowWeights[index] = weight + deficit / rowWeights.length;
      });
    }
    for (const column of columnLocations) {
      const deficit =
        1 - column.reduce((total, entry) => total + weights[entry.row][entry.offset], 0);
      largestError = Math.max(largestError, Math.abs(deficit));
      for (const {row, offset} of column) weights[row][offset] += deficit / column.length;
    }
    if (largestError < 1e-13) {
      converged = true;
      break;
    }
  }
  if (!converged) throw new Error('Local variance oracle did not balance neighborhood weights');

  return neighborhoods.reduce((sum, neighborhood, row) => {
    const differences = neighborhood.map(
      column => weightedResponses[column] - weightedResponses[row]
    );
    const centeredMean = differences.reduce(
      (total, difference, offset) => total + weights[row][offset] * difference,
      0
    );
    return (
      sum +
      differences.reduce(
        (total, difference, offset) =>
          total + weights[row][offset] * (difference - centeredMean) ** 2,
        0
      )
    );
  }, 0);
}
