// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const CELL_COUNT = 4;
export const SLICE_COUNT = 2;
export const TEMPORAL_WINDOW = 1;
export const SELF_WEIGHT = 1;
export const EXTREME_EXCLUDED_WEIGHT = 2 ** 80;
export const EXCLUSION_MODES = ['mask', 'non-finite bins'] as const;

export type GiStarFixture = {
  values: Float32Array;
  mask?: Uint32Array;
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
  sliceCount: number;
  temporalWindow: number;
};

export function createExcludedWeightFixture(
  exclusion: (typeof EXCLUSION_MODES)[number],
  excludedWeight?: number
): GiStarFixture {
  const masked = exclusion === 'mask';
  const includeEdge = excludedWeight !== undefined;
  const rowEnd = includeEdge ? 3 : 2;
  const participatingWeights = [1 + 2 ** -12, 1];
  return {
    values: Float32Array.of(0, 3, 4, 5, 1, 2, masked ? 64 : NaN, masked ? -64 : Infinity),
    mask: masked ? Uint32Array.of(1, 1, 1, 0) : undefined,
    offsets: Uint32Array.of(0, rowEnd, rowEnd, rowEnd, rowEnd),
    neighbors: includeEdge ? Uint32Array.of(1, 2, 3) : Uint32Array.of(1, 2),
    weights: Float32Array.from(
      includeEdge ? [...participatingWeights, excludedWeight] : participatingWeights
    ),
    sliceCount: SLICE_COUNT,
    temporalWindow: TEMPORAL_WINDOW
  };
}

export function createMixedValidityFixture(includeFocalEdge: boolean): GiStarFixture {
  return {
    values: Float32Array.of(0, 3, 4, NaN),
    offsets: includeFocalEdge ? Uint32Array.of(0, 1, 2) : Uint32Array.of(0, 0, 1),
    neighbors: includeFocalEdge ? Uint32Array.of(1, 0) : Uint32Array.of(0),
    weights: includeFocalEdge ? Float32Array.of(4, 4) : Float32Array.of(4),
    sliceCount: SLICE_COUNT,
    temporalWindow: 0
  };
}

/** Direct float64 Gi*, evaluating a coefficient (possibly zero) for every valid population bin. */
export function computeGiStarReference(fixture: GiStarFixture) {
  const {values, mask, offsets, neighbors, weights, sliceCount, temporalWindow} = fixture;
  const observations = Array.from(values, (value, bin) => ({
    value,
    cell: Math.floor(bin / sliceCount),
    slice: bin % sliceCount
  })).filter(({value, cell}) => (mask === undefined || mask[cell] !== 0) && Number.isFinite(value));
  const includedCount = observations.length;
  const denominator = Math.max(includedCount, 1);
  const mean = observations.reduce((sum, {value}) => sum + value, 0) / denominator;
  const variance =
    observations.reduce((sum, {value}) => sum + (value - mean) ** 2, 0) / denominator;
  const scores = new Float64Array(values.length).fill(NaN);
  for (const focal of observations) {
    const spatialWeights = new Float64Array(offsets.length - 1);
    spatialWeights[focal.cell] = SELF_WEIGHT;
    for (let slot = offsets[focal.cell]; slot < offsets[focal.cell + 1]; slot++) {
      spatialWeights[neighbors[slot]] = weights[slot];
    }
    let numerator = 0;
    let weightSum = 0;
    let squaredWeightSum = 0;
    for (const {value, cell, slice} of observations) {
      const coefficient =
        slice <= focal.slice && slice >= focal.slice - temporalWindow ? spatialWeights[cell] : 0;
      numerator += coefficient * (value - mean);
      weightSum += coefficient;
      squaredWeightSum += coefficient ** 2;
    }
    const spread = (includedCount * squaredWeightSum - weightSum ** 2) / (includedCount - 1);
    if (includedCount >= 2 && variance > 0 && spread > 0) {
      scores[focal.cell * sliceCount + focal.slice] = numerator / Math.sqrt(variance * spread);
    }
  }
  return {
    scores,
    globalStatistics: [includedCount, mean, variance, Math.sqrt(variance)],
    includedCount
  };
}
