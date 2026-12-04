// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialBlockRangeSearchOptions} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-range-parameters';

export const MISSING_RANGE_FOLD = 0xffffffff;
export const RANGE_POSITIONS = Float32Array.of(0, 0, 1, 0, 8, 0, 9, 0);
export const RANGE_BLOCKS = Uint32Array.of(99, 99, 7, MISSING_RANGE_FOLD);
export const RANGE_PREDICTIONS = Float32Array.of(-7, 0, -8, 0, 16, 0, 17, 0);
export const TIED_PREDICTIONS = Float32Array.of(2, 0, 7, 0, 10, 0, 11, 0);
export const RANGE_SEARCH = {minimumRange: 1, maximumRange: 16, rangeTolerance: 4};
export const KS_BOUNDARY_POSITIONS = Float32Array.from({length: 38}, (_, index) =>
  index % 2 === 0 ? index / 2 : 0
);
export const KS_BOUNDARY_PREDICTIONS = Float32Array.of(20, 0);
export const KS_BOUNDARY_SEARCH = {minimumRange: 100, maximumRange: 100};

type RangeFixture = {
  name: string;
  rangeSearch: GPUSpatialBlockRangeSearchOptions;
  positions: Float32Array;
  predictions: Float32Array;
  folds: readonly number[];
  bufferDistance?: number;
  maximumFoldFraction?: number;
  usesPackedParameters?: boolean;
  diagnostics: readonly number[];
  searchStatus: readonly number[];
};

const interior: RangeFixture = {
  name: 'selects a noninteger interior range and skips empty-fold candidates',
  rangeSearch: RANGE_SEARCH,
  positions: RANGE_POSITIONS,
  predictions: RANGE_PREDICTIONS,
  folds: [0, 0, 1, 1],
  // Candidate order 1, 16, 8.5, 4.75, 12.25. The two groups at 4.75 have
  // cross-fold nearest distances [8, 7, 7, 8], exactly the prediction ECDF.
  diagnostics: [0, 5, 0, 4.75, 1, 1 / 70],
  searchStatus: [5, 1, 0, 1]
};

export const RANGE_FIXTURES: readonly RangeFixture[] = [
  interior,
  {
    ...interior,
    name: 'uses both axes of the square grid',
    positions: Float32Array.of(0, 0, 0, 1, 8, 0, 8, 1),
    predictions: Float32Array.of(-7, 0, -8, 0, 15, 1, 16, 1),
    diagnostics: [0, 5, 0.5, 4.75, 1, 1 / 70]
  },
  {
    ...interior,
    name: 'scores the diagonal nearest pairs using Euclidean distance',
    positions: Float32Array.of(0, 0, 1, 0, 4, 4, 5, 4),
    predictions: Float32Array.of(-3, -4, 1, -5, 4, 9, 5, 9),
    rangeSearch: {minimumRange: 3, maximumRange: 3},
    // The sample distances are [sqrt(32), 5, 5, sqrt(32)]. Each prediction distance is 5.
    diagnostics: [0, 1, (Math.sqrt(32) - 5) / 2, 3, 1, 1 / 70],
    searchStatus: [1, 1, 0, 0]
  },
  {
    ...interior,
    name: 'replaces the first minimizer with a smaller equally scoring range',
    rangeSearch: {minimumRange: 1, maximumRange: 7, rangeTolerance: 1.5},
    // The probes are 1, 7, 4, 2.5, 5.5. All but 1 reproduce the prediction ECDF.
    diagnostics: [0, 5, 0, 2.5, 1, 1 / 70]
  },
  {
    ...interior,
    name: 'normalizes the empirical distributions by their different sample counts',
    predictions: Float32Array.of(16, 0, 16, 0, 16, 0),
    usesPackedParameters: true,
    diagnostics: [0, 5, 0.5, 4.75, 1, 1 / 35]
  },
  {
    ...interior,
    name: 'retains the smallest sampled range on a flat nonzero objective',
    rangeSearch: {minimumRange: 4.75, maximumRange: 5.25, rangeTolerance: 0.125},
    predictions: Float32Array.of(15, 0, 15, 0, 15, 0, 15, 0),
    diagnostics: [0, 5, 1.5, 4.75, 1, 1 / 70]
  },
  {
    ...interior,
    name: 'publishes the best feasible endpoint when the evaluation budget expires',
    rangeSearch: {...RANGE_SEARCH, maximumIterations: 2},
    folds: [0, 1, 0, 1],
    diagnostics: [0, 2, 6.5, 1, 1, 1 / 70],
    searchStatus: [2, 0, 1, 1]
  },
  {
    ...interior,
    name: 'rejects a range interval whose samples all leave an empty fold',
    rangeSearch: {minimumRange: 12, maximumRange: 16, rangeTolerance: 2},
    folds: Array(4).fill(MISSING_RANGE_FOLD),
    diagnostics: [2, 3, NaN, NaN, 1, 1 / 70],
    searchStatus: [3, 1, 0, 1]
  },
  {
    ...interior,
    name: 'rejects a nonempty three-to-one split above the fold cap',
    rangeSearch: {minimumRange: 8.5, maximumRange: 8.5},
    maximumFoldFraction: 0.74,
    folds: Array(4).fill(MISSING_RANGE_FOLD),
    diagnostics: [2, 1, NaN, NaN, 1, 1 / 70],
    searchStatus: [1, 1, 0, 0]
  },
  {
    ...interior,
    name: 'scores before the inclusive training buffer empties both training masks',
    rangeSearch: {minimumRange: 2, maximumRange: 2},
    bufferDistance: 8,
    diagnostics: [0, 1, 0, 2, 1, 1 / 70],
    searchStatus: [1, 1, 0, 0]
  }
];

function distance(first: Float32Array, row: number, second: Float32Array, other: number) {
  return Math.hypot(first[2 * row] - second[2 * other], first[2 * row + 1] - second[2 * other + 1]);
}

function nearestDistances(
  queries: Float32Array,
  samples: Float32Array,
  eligible: (query: number, sample: number) => boolean
) {
  const sampleRows = Array.from({length: samples.length / 2}, (_, row) => row);
  return Array.from({length: queries.length / 2}, (_, query) =>
    Math.min(
      ...sampleRows
        .filter(sample => eligible(query, sample))
        .map(sample => distance(queries, query, samples, sample))
    )
  );
}

export function getReferenceRangeObjective(
  positions: Float32Array,
  predictions: Float32Array,
  folds: ArrayLike<number>
): number {
  const sampleDistances = nearestDistances(
    positions,
    positions,
    (row, other) => folds[row] !== folds[other]
  );
  const predictionDistances = nearestDistances(predictions, positions, () => true);
  const cuts = [...new Set([...sampleDistances, ...predictionDistances])].sort(
    (first, second) => first - second
  );
  return cuts.slice(1).reduce((objective, upper, index) => {
    const lower = cuts[index];
    const sampleCDF =
      sampleDistances.filter(value => value <= lower).length / sampleDistances.length;
    const predictionCDF =
      predictionDistances.filter(value => value <= lower).length / predictionDistances.length;
    return objective + (upper - lower) * Math.abs(sampleCDF - predictionCDF);
  }, 0);
}

/** Brute-force every labeling of the tiny pooled samples, including labels within tied groups. */
export function getReferenceRangeKS(positions: Float32Array, predictions: Float32Array) {
  const leaveOneOut = nearestDistances(positions, positions, (row, other) => row !== other);
  const predictionDistances = nearestDistances(predictions, positions, () => true);
  const pooled = [...leaveOneOut, ...predictionDistances];
  const cutPoints = [...new Set(pooled)];
  const numerator = (first: number[], second: number[]) =>
    Math.max(
      0,
      ...cutPoints.map(
        cut =>
          first.filter(value => value <= cut).length * second.length -
          second.filter(value => value <= cut).length * first.length
      )
    );
  const observed = numerator(leaveOneOut, predictionDistances);
  let crossings = 0;
  let labelings = 0;
  for (let labeling = 0; labeling < 2 ** pooled.length; labeling++) {
    const first = pooled.filter((_, index) => (labeling & (1 << index)) !== 0);
    if (first.length !== leaveOneOut.length) continue;
    const second = pooled.filter((_, index) => (labeling & (1 << index)) === 0);
    if (numerator(first, second) >= observed) crossings++;
    labelings++;
  }
  return [
    observed / (leaveOneOut.length * predictionDistances.length),
    crossings / labelings
  ] as const;
}

export function getReferenceRangeMasks(
  positions: Float32Array,
  folds: ArrayLike<number>,
  bufferDistance = 0
) {
  const rows = Array.from(folds, (_, row) => row);
  const validCount = rows.filter(row => folds[row] < 2).length;
  const testing: number[] = [];
  const training: number[] = [];
  const counts: number[] = [];
  const status: number[] = [];
  for (let fold = 0; fold < 2; fold++) {
    const heldOut = rows.filter(row => folds[row] === fold);
    const retained = rows.filter(
      row =>
        folds[row] < 2 &&
        folds[row] !== fold &&
        heldOut.every(other => distance(positions, row, positions, other) > bufferDistance)
    );
    testing.push(...rows.map(row => Number(heldOut.includes(row))));
    training.push(...rows.map(row => Number(retained.includes(row))));
    counts.push(retained.length, heldOut.length, validCount - retained.length - heldOut.length);
    status.push(Number(retained.length === 0) | (heldOut.length === 0 ? 2 : 0));
  }
  return {training, testing, counts, status};
}
