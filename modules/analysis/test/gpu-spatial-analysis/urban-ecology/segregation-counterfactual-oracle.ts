// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const BASELINE = Float32Array.of(2, 6, 4, 12, 4, 4, 6, 2);
export const FINAL = Float32Array.of(0, 8, 4, 4, 8, 8, 8, 0);
export const UNMATCHED_FINAL = Float32Array.of(0, 8, NaN, NaN, 8, 8, 8, 0);
export const BASELINE_IDS = Uint32Array.of(11, 22, 33, 44);
export const REORDERED_FINAL_IDS = Uint32Array.of(33, 11, 44, 22);
export const UNMATCHED_FINAL_IDS = Uint32Array.of(33, 11, 44, 55);
export const REORDERED_FINAL = Float32Array.of(8, 8, 0, 8, 8, 0, 4, 4);

// Baseline focal shares [1/4, 1/4, 1/2, 3/4] have percentile ranks [3/8, 3/8, 3/4, 1].
// The comparison order statistics are [0, 1/2, 1/2, 1]. At positions [9/8, 9/8, 9/4, 3]
// their mapped shares are [1/2, 1/2, 5/8, 1]. Multiply by baseline sizes [8, 16, 8, 8].
// Final focal ranks [1/4, 5/8, 5/8, 1] have positions [3/4, 15/8, 15/8, 3] in the
// ordered baseline shares, giving [1/4, 15/32, 15/32, 3/4]. Final sizes are [8, 8, 16, 8].
export const COMPOSITION = {
  compositionOnly: Float32Array.of(4, 4, 8, 8, 5, 3, 8, 0),
  spatialOnly: Float32Array.of(2, 6, 15 / 4, 17 / 4, 15 / 2, 17 / 2, 6, 2)
};

export const DUAL_COMPOSITION = {
  // Independent complement mapping from sorted final shares [0, 1/2, 1/2, 1] gives
  // [13/16, 13/16, 1/2, 3/8]. The reverse mapping gives [3/4, 23/32, 23/32, 7/16].
  compositionOnly: Float32Array.of(4, 13 / 2, 8, 13, 5, 4, 8, 3),
  spatialOnly: Float32Array.of(2, 6, 15 / 4, 23 / 4, 15 / 2, 23 / 2, 6, 7 / 2)
};

// In share mode each regional denominator cancels in the mapping/renormalization ratio.
// The four interpolated comparison counts per column have sums [26,25] and [18,28].
export const SHARE = {
  compositionOnly: Float32Array.of(
    (3 * 16) / 26,
    (8 * 24) / 25,
    (7.5 * 16) / 26,
    (8 * 24) / 25,
    (7.5 * 16) / 26,
    (6 * 24) / 25,
    (8 * 16) / 26,
    (3 * 24) / 25
  ),
  spatialOnly: Float32Array.of(
    (3.5 * 20) / 18,
    (9.75 * 20) / 28,
    (4 * 20) / 18,
    (5 * 20) / 28,
    (5.25 * 20) / 18,
    (9.75 * 20) / 28,
    (5.25 * 20) / 18,
    (3.5 * 20) / 28
  )
};

// The forward focal percentile lands between two zeros. The reverse comparison distribution
// is constant at 1/4 for both groups, so every reverse count is exactly one.
export const ZERO_CORRECTION_BASELINE = Float32Array.of(1, 1, 1, 1, 1, 1, 1, 1);
export const ZERO_CORRECTION_FINAL = Float32Array.of(0, 1, 0, 1, 0, 1, 4, 1);
export const ZERO_CORRECTION_COMPOSITION = Float32Array.of(NaN, 1, NaN, 1, NaN, 1, NaN, 1);

export const EXTREME_COMPOSITION_INPUT = Float32Array.of(2 ** 60, 1);
export const EXTREME_COMPOSITION_LEGACY = Float32Array.of(2 ** 60, 0);

/** Two-group D as the positive side of the difference between the normalized count vectors. */
export function getDissimilarity(populations: Float32Array): number {
  let focalTotal = 0;
  let complementTotal = 0;
  if (!populations.every(value => Number.isFinite(value) && value >= 0)) return NaN;
  for (let offset = 0; offset < populations.length; offset += 2) {
    focalTotal += populations[offset];
    complementTotal += populations[offset + 1];
  }
  if (focalTotal === 0 || complementTotal === 0) return NaN;
  let dissimilarity = 0;
  for (let offset = 0; offset < populations.length; offset += 2) {
    dissimilarity += Math.max(
      0,
      populations[offset] / focalTotal - populations[offset + 1] / complementTotal
    );
  }
  return dissimilarity;
}

/** Closed-form D and Shapley terms for the exact dyadic composition fixture. */
export const COMPOSITION_INDICES = [3 / 8, 8 / 25, 1376 / 6391, 2 / 5];
export const COMPOSITION_DECOMPOSITION = [
  2 / 5 - 3 / 8,
  (8 / 25 - 3 / 8 + 2 / 5 - 1376 / 6391) / 2,
  (1376 / 6391 - 3 / 8 + 2 / 5 - 8 / 25) / 2,
  0
];
