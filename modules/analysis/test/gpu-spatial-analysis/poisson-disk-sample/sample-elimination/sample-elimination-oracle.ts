// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../../src/analysis-core/kernels/philox-random';

/** Area giving an interaction distance of four for the requested sample size. */
export function getFourUnitCutoffArea(sampleCount: number): number {
  // A hexagonal packing uses 2*sqrt(3)*r^2 of domain area for each sample; r = 2.
  return Math.fround(8 * Math.sqrt(3) * sampleCount);
}

/** Two clusters plus an isolate. Removing row 1 immediately demotes its two neighbors. */
export const RECALCULATION_CLOUD = Float32Array.of(0, 0, 1, 0, 2.25, 0, 10, 0, 10.75, 0, 20, 8);
/** A duplicate pair, a three-point cluster, and an isolate. Limiting weights changes the winner. */
export const WEIGHT_LIMIT_CLOUD = Float32Array.of(0, 0, 0, 0, 10, 0, 10.75, 0, 11.5, 0, 25, 0);
/** The left three rows are well separated in y. The right-hand center must be removed. */
export const PLANAR_COORDINATE_CLOUD = Float32Array.of(
  0,
  0,
  0,
  10,
  0,
  20,
  10,
  0,
  10.75,
  0,
  11.5,
  0
);
/** At cutoff 4, both permutations have adjacent weights of (1/8)^8 and a unique middle. */
export const WEAK_WEIGHT_CASES = [
  {positions: Float32Array.of(0, 0, 3.5, 0, 7, 0), retainedRows: [0, 2]},
  {positions: Float32Array.of(3.5, 0, 0, 0, 7, 0), retainedRows: [1, 2]},
  // After one of the two central rows is removed, the other still has two tiny
  // positive terms. Both endpoints have one, so the second central row must go.
  {positions: Float32Array.of(0, 0, 0.015625, 0, -3.9375, 0, 3.9375, 0), retainedRows: [2, 3]}
];
/** Every inter-point distance is outside the support of the weight function. */
export const TIED_CLOUD = Float32Array.from({length: 24}, (_, word) =>
  word % 2 === 0 ? 10 * (word / 2) : 0
);

/**
 * Rebuild and sort the entire crowding ranking for every removal. No pair matrix, score
 * subtraction, or positional tie comes from the implementation under test. The test shares
 * only the underlying Philox primitive with the production code.
 */
export function orderSampleEliminationOnCPU(
  positions: Float32Array,
  sampleCount: number,
  area: number,
  seed = 0,
  maximumIterations = Infinity,
  weightLimiting = true
) {
  const candidates = Array.from({length: positions.length / 2}, (_, row) => ({
    row,
    x: positions[2 * row],
    y: positions[2 * row + 1],
    // 'ELIM' is the stream's fourth counter word; the key is registered for Poisson sampling.
    priority: getPhilox4x32(
      [row, 0, 0, 0x454c494d],
      [seed, PHILOX_PURPOSES.poissonDiskSampling.id]
    )[0]
  })).filter(candidate => Number.isFinite(candidate.x) && Number.isFinite(candidate.y));
  const removedRows: number[] = [];
  if (sampleCount === 0) return {retainedRows: [] as number[], removedRows};
  const support = Math.sqrt((2 * area) / (Math.sqrt(3) * sampleCount));
  const floorDistance = weightLimiting
    ? support * 0.65 * (1 - (sampleCount / candidates.length) ** (3 / 2))
    : 0;

  while (candidates.length > sampleCount && removedRows.length < maximumIterations) {
    const ranked = candidates.map(candidate => {
      const score = candidates.reduce((sum, neighbor) => {
        if (neighbor === candidate) return sum;
        const distance = Math.hypot(candidate.x - neighbor.x, candidate.y - neighbor.y);
        if (distance >= support) return sum;
        const weight = ((support - Math.max(floorDistance, distance)) / support) ** 8;
        return sum + weight;
      }, 0);
      return {...candidate, score};
    });
    ranked.sort(
      (first, second) =>
        second.score - first.score || second.priority - first.priority || second.row - first.row
    );
    const removedRow = ranked[0].row;
    removedRows.push(removedRow);
    candidates.splice(
      candidates.findIndex(candidate => candidate.row === removedRow),
      1
    );
  }
  return {retainedRows: candidates.map(candidate => candidate.row), removedRows};
}
