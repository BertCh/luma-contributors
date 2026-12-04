// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {FloatWindowFrame, FloatWindowRow} from './streaming-window-float-oracle';

export const FLOAT_WINDOW_GROUP_COUNT = 257;
export const FLOAT_WINDOW_BATCH_CAPACITY = 6;
export const FLOAT_WINDOW_RESIDENT_CAPACITY = 4;

const LAST_GROUP = FLOAT_WINDOW_GROUP_COUNT - 1;
const CANCELLING_VALUE = 2 ** 60;
const SMALLEST_FLOAT = 2 ** -149;
const HALF_SUBNORMAL_SQUARE = 2 ** -75;
const SQUARE_OVERFLOW_PAIR = 1.5 * 2 ** 63;
const LARGEST_VALUE_BELOW_SQUARE_LIMIT = 2 ** 64 - 2 ** 40;
const LARGE_TIME = 1n << 54n;

function groups(rowsByGroup: Record<number, readonly FloatWindowRow[]> = {}) {
  return Array.from({length: FLOAT_WINDOW_GROUP_COUNT}, (_, group) => rowsByGroup[group] ?? []);
}

const CAPACITY_RETRY_BATCH = groups({
  0: [[11n, 0.5]],
  [LAST_GROUP]: [
    [10n, 4.5],
    [11n, -0.25]
  ]
});

export const FLOAT_WINDOW_CAPACITY_FRAMES: readonly FloatWindowFrame[] = [
  {
    start: 9n,
    end: 10n,
    resetWord: 1,
    groups: groups({
      0: [[9n, 3.5]],
      [LAST_GROUP]: [
        [9n, 1.5],
        [10n, 2.25],
        [10n, 3.5]
      ]
    })
  },
  // Two incoming rows fit on their own. Adding three survivors would require five slots.
  {start: 9n, end: 11n, groups: CAPACITY_RETRY_BATCH},
  // Retry the exact same batch after aging out one survivor in each group.
  {start: 10n, end: 11n, groups: CAPACITY_RETRY_BATCH}
];

export const FLOAT_WINDOW_SQUARE_OVERFLOW_RESET: FloatWindowFrame = {
  start: 2n,
  end: 2n,
  resetWord: 1,
  groups: groups({0: [[2n, 0.75]], [LAST_GROUP]: [[2n, 2 ** 64]]})
};

export const FLOAT_WINDOW_FRAMES: readonly FloatWindowFrame[] = [
  {start: -2n, end: 0n, groups: groups({0: [[0n, 42]]})},
  {
    start: -2n,
    end: 0n,
    resetWord: 1,
    groups: groups({
      0: [
        [-1n, CANCELLING_VALUE],
        [0n, 0.75],
        [-1n, -CANCELLING_VALUE],
        [0n, SMALLEST_FLOAT],
        [9n, NaN]
      ],
      [LAST_GROUP]: [
        [-2n, -0],
        [-2n, 0],
        [9n, Infinity],
        [9n, -Infinity],
        [9n, NaN, false],
        [9n, 1, false]
      ]
    })
  },
  {
    start: 0n,
    end: 0n,
    groups: groups({
      0: [
        [-1n, 123],
        [0n, -0.25]
      ]
    })
  },
  {
    start: 1n,
    end: 1n,
    groups: groups({
      0: [[1n, 8]],
      [LAST_GROUP]: [
        [1n, 1],
        [1n, 2],
        [1n, 3],
        [1n, 4],
        [1n, 5]
      ]
    })
  },
  {
    // Retrying from the last committed bounds proves the failed expiry left them intact.
    start: 0n,
    end: 1n,
    groups: groups({
      0: [[1n, -0.125]],
      1: [
        [1n, 1],
        [1n, 2 ** -24]
      ],
      2: [
        [1n, -1],
        [1n, -(2 ** -24)],
        [1n, -SMALLEST_FLOAT]
      ],
      [LAST_GROUP]: [
        [1n, HALF_SUBNORMAL_SQUARE],
        [1n, -HALF_SUBNORMAL_SQUARE]
      ]
    })
  },
  {
    start: 1n,
    end: 2n,
    groups: groups({
      0: [[2n, -1.25]],
      [LAST_GROUP]: [
        [2n, SQUARE_OVERFLOW_PAIR],
        [2n, -SQUARE_OVERFLOW_PAIR]
      ]
    })
  },
  {start: 1n, end: 2n, groups: groups({0: [[1n, 0.125]]})},
  {
    start: 2n,
    end: 2n,
    groups: groups({0: [[2n, -SMALLEST_FLOAT]], [LAST_GROUP]: [[2n, HALF_SUBNORMAL_SQUARE]]})
  },
  {
    start: 2n,
    end: 3n,
    groups: groups({0: [[3n, 0.5]], 1: [[1n, -Infinity]], [LAST_GROUP]: [[4n, 1]]})
  },
  {
    start: 2n,
    end: 3n,
    groups: groups({0: [[3n, 0.5]], [LAST_GROUP]: Array.from({length: 7}, () => [2n, 1] as const)})
  },
  {start: 2n, end: 1n, groups: groups()},
  {start: 2n, end: 3n, resetWord: 2, groups: groups()},
  FLOAT_WINDOW_SQUARE_OVERFLOW_RESET,
  {
    start: LARGE_TIME - 1n,
    end: LARGE_TIME,
    groups: groups({
      0: [
        [LARGE_TIME, 4.25],
        [LARGE_TIME - 1n, -1.5]
      ]
    })
  },
  {start: LARGE_TIME, end: LARGE_TIME, groups: groups()},
  {start: LARGE_TIME - 1n, end: LARGE_TIME, groups: groups()},
  {start: -1n, end: -1n, resetWord: 1, groups: groups({0: [[-1n, -0.5]]})},
  {
    start: 0n,
    end: 0n,
    groups: groups({
      0: [
        [0n, LARGEST_VALUE_BELOW_SQUARE_LIMIT],
        [0n, 3 * 2 ** 50]
      ]
    })
  },
  {
    start: 1n,
    end: 1n,
    groups: groups({
      0: [
        [1n, LARGEST_VALUE_BELOW_SQUARE_LIMIT],
        [1n, 5 * 2 ** 50]
      ]
    })
  }
];
