// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_RANK = 0xffffffff;

function getExpectedRankMarkovOutputs(
  stateCount: number,
  ranks: readonly number[],
  transitions: readonly (readonly [origin: number, destination: number, count: number])[],
  ignored: number,
  mobility: readonly number[]
) {
  const counts = new Uint32Array(stateCount ** 2);
  const rowTotals = new Uint32Array(stateCount);
  const probabilities = new Float32Array(counts.length);
  for (const [origin, destination, count] of transitions) {
    counts[origin * stateCount + destination] = count;
    rowTotals[origin] += count;
  }
  for (const [origin, destination, count] of transitions) {
    probabilities[origin * stateCount + destination] = count / rowTotals[origin];
  }
  return {
    ranks: Uint32Array.from(ranks),
    counts,
    rowTotals,
    probabilities,
    ignored: Uint32Array.of(ignored),
    mobility: Float32Array.from(mobility)
  };
}

const missingRows = [MISSING_RANK, MISSING_RANK, MISSING_RANK];

export const INTERPOLATED_TIES = {
  rowCount: 6,
  periodCount: 5,
  // Interpolated A = [0,2,4,6,6], B = [4,4,4,4,4], C = [2,2,2,4,6].
  // D has no left endpoint, E has no right endpoint and F is masked.
  values: Float32Array.from(
    [
      [0, 4, 2, NaN, 9, 100],
      [NaN, 4, NaN, 9, 9, 100],
      [Infinity, 4, 2, 9, 9, 100],
      [6, 4, -Infinity, 9, 9, 100],
      [6, 4, 6, 9, NaN, 100]
    ].flat()
  ),
  mask: Uint32Array.of(1, 3, 1, 1, 1, 0),
  expected: getExpectedRankMarkovOutputs(
    11,
    [
      4,
      0,
      2,
      ...missingRows,
      3,
      0,
      3,
      ...missingRows,
      1,
      1,
      4,
      ...missingRows,
      0,
      3,
      3,
      ...missingRows,
      1,
      4,
      1,
      ...missingRows
    ],
    [
      [0, 0, 1],
      [0, 1, 2],
      [1, 0, 1],
      [1, 3, 1],
      [2, 3, 1],
      [3, 1, 2],
      [3, 4, 2],
      [4, 3, 2]
    ],
    12,
    [1 / 3, 2 / 3, 2 / 3, 2 / 3]
  )
};

/** Two included rows cross at period 129; the first row's 257-slot gap spans scan blocks. */
export const LONG_PANEL_GAP = {
  rowCount: 3,
  periodCount: 259,
  values: Float32Array.from(
    Array.from({length: 259}, (_, period) => [
      period === 0 || period === 258 ? 2 * period : NaN,
      258,
      period === 258 ? NaN : 1000
    ]).flat()
  ),
  mask: Uint32Array.of(1, 1, 1),
  expected: {
    ...getExpectedRankMarkovOutputs(
      5,
      Array.from({length: 259}, (_, period) =>
        period < 129
          ? [2, 0, MISSING_RANK]
          : period === 129
            ? [1, 1, MISSING_RANK]
            : [0, 2, MISSING_RANK]
      ).flat(),
      [
        [0, 0, 256],
        [0, 1, 1],
        [1, 0, 1],
        [1, 2, 1],
        [2, 1, 1],
        [2, 2, 256]
      ],
      258,
      Array.from({length: 258}, (_, period) => (period === 128 || period === 129 ? 0.5 : 0))
    ),
    // The three active states communicate. Symmetric counts give stationary mass
    // proportional to each state's outgoing total, with zero mass in the empty states.
    steadyStates: Float32Array.of(257 / 516, 2 / 516, 257 / 516, 0, 0),
    stateSparsity: Uint32Array.of(1, 2),
    converged: Uint32Array.of(1)
  }
};

const FLOAT32_MAXIMUM = (2 - 2 ** -23) * 2 ** 127;

export const SIGNED_ZERO_TIES = {
  rowCount: 2,
  periodCount: 5,
  values: Float32Array.of(-FLOAT32_MAXIMUM, 0, NaN, 0, NaN, -0, NaN, 0, FLOAT32_MAXIMUM, 0),
  mask: Uint32Array.of(1, 1),
  expected: getExpectedRankMarkovOutputs(
    3,
    [2, 0, 2, 0, 1, 1, 0, 2, 0, 2],
    [
      [0, 0, 2],
      [0, 1, 1],
      [1, 0, 1],
      [1, 2, 1],
      [2, 1, 1],
      [2, 2, 2]
    ],
    0,
    [0, 0.5, 0.5, 0]
  )
};

export const RATIONAL_CROSSING = {
  rowCount: 2,
  periodCount: 11,
  // The first row follows -63 + 9 * period. Its exact tie at period 7 connects
  // both outer states to the midrank and the midrank back to both outer states.
  values: Float32Array.from(
    Array.from({length: 11}, (_, period) => [
      period === 0 ? -63 : period === 10 ? 27 : NaN,
      0
    ]).flat()
  ),
  mask: Uint32Array.of(1, 1),
  expected: getExpectedRankMarkovOutputs(
    3,
    [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 1, 1, 0, 2, 0, 2, 0, 2],
    [
      [0, 0, 8],
      [0, 1, 1],
      [1, 0, 1],
      [1, 2, 1],
      [2, 1, 1],
      [2, 2, 8]
    ],
    0,
    [0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0]
  )
};

/** A three-cycle of ranks, whose inverse is the three-cycle of geographic occupants. */
export const GEOGRAPHIC_INTERPOLATION = {
  values: Float32Array.of(3, 2, 1, NaN, 1, 3, 1, 0, 4),
  ranks: Uint32Array.of(0, 1, 2, 1, 2, 0, 1, 2, 0),
  counts: {
    'full-rank': Uint32Array.of(1, 1, 0, 0, 1, 1, 1, 0, 1),
    'geographic-rank': Uint32Array.of(1, 0, 1, 1, 1, 0, 0, 1, 1)
  }
};

export const RANK_MARKOV_OPTION_FIXTURES = {
  'ties created by multiple gaps': INTERPOLATED_TIES,
  'a gap spanning scan blocks': LONG_PANEL_GAP,
  'signed zeros and opposite finite extremes': SIGNED_ZERO_TIES,
  'an exact zero crossing at seven tenths': RATIONAL_CROSSING
};
