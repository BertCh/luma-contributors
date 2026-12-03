// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {StreamingWindowFrame} from './streaming-window-oracle';

export const GROUP_COUNT = 3;
export const BATCH_CAPACITY = 4;
export const RESIDENT_CAPACITY = 4;

// The next four ticks cross a low-word wrap and cannot be represented distinctly as doubles.
export const ANCHOR = (1n << 55n) + (1n << 32n) - 2n;
const NEGATIVE_EXTREME = -(2 ** 31);
const POSITIVE_EXTREME = 2 ** 31 - 1;
const LATEST_TIME = (1n << 63n) - 1n;

export const STREAMING_WINDOW_FRAMES: readonly StreamingWindowFrame[] = [
  {start: -3n, end: 1n, groups: [[], [], []]},
  {start: -3n, end: 1n, reset: true, groups: [[[2n, 5]], [], []]},
  {
    start: -3n,
    end: 1n,
    reset: true,
    groups: [
      [
        [-1n, NEGATIVE_EXTREME],
        [0n, POSITIVE_EXTREME],
        [-3n, 9],
        [-2n, -4]
      ],
      [
        [-3n, 8],
        [-3n, 8],
        [1n, -5],
        [2n, 77, false]
      ],
      []
    ]
  },
  {
    start: -2n,
    end: 2n,
    groups: [
      [
        [-3n, 1],
        [2n, POSITIVE_EXTREME]
      ],
      [],
      [[-2n, 11]]
    ]
  },
  {
    start: -1n,
    end: ANCHOR + 4n,
    groups: [
      [
        [1n, NEGATIVE_EXTREME],
        [ANCHOR + 2n, NEGATIVE_EXTREME]
      ],
      [[1n, 19]],
      []
    ]
  },
  {
    start: 0n,
    end: ANCHOR + 4n,
    groups: [
      [
        [1n, NEGATIVE_EXTREME],
        [ANCHOR + 2n, NEGATIVE_EXTREME]
      ],
      [[0n, 19]],
      [
        [ANCHOR + 4n, NEGATIVE_EXTREME],
        [ANCHOR, NEGATIVE_EXTREME],
        [ANCHOR + 2n, NEGATIVE_EXTREME],
        [ANCHOR + 1n, NEGATIVE_EXTREME]
      ]
    ]
  },
  {start: ANCHOR + 1n, end: ANCHOR + 4n, groups: [[], [], []]},
  {start: ANCHOR, end: ANCHOR + 4n, groups: [[], [], []]},
  {start: ANCHOR + 1n, end: ANCHOR + 3n, groups: [[], [], []]},
  {start: ANCHOR + 1n, end: ANCHOR + 4n, groups: [[], [[ANCHOR + 5n, 3]], []]},
  {
    start: ANCHOR + 1n,
    end: ANCHOR + 4n,
    reset: true,
    groups: [
      [
        [ANCHOR + 1n, 1],
        [ANCHOR + 1n, 2],
        [ANCHOR + 1n, 3],
        [ANCHOR + 1n, 4],
        [ANCHOR + 1n, 5]
      ],
      [],
      []
    ]
  },
  {start: ANCHOR + 1n, end: ANCHOR + 4n, resetWord: 2, groups: [[], [], []]},
  {start: ANCHOR + 2n, end: ANCHOR + 1n, reset: true, groups: [[], [], []]},
  {start: -10n, end: -8n, reset: true, groups: [[], [[-8n, 0]], []]},
  {start: -7n, end: -7n, groups: [[], [], []]},
  {
    start: -(1n << 63n),
    end: LATEST_TIME,
    reset: true,
    groups: [
      [
        [0n, 2],
        [-(1n << 63n), -3],
        [LATEST_TIME, 4]
      ],
      [],
      []
    ]
  },
  {start: LATEST_TIME, end: LATEST_TIME, groups: [[], [], []]},
  {
    start: LATEST_TIME,
    end: LATEST_TIME,
    // Group zero has five requested residents; the invalid count in group one must
    // not suppress group zero's overflow evidence.
    groups: [
      [
        [LATEST_TIME, 1],
        [LATEST_TIME, 2],
        [LATEST_TIME, 3],
        [LATEST_TIME, 4]
      ],
      [
        [LATEST_TIME, 1],
        [LATEST_TIME, 2],
        [LATEST_TIME, 3],
        [LATEST_TIME, 4],
        [LATEST_TIME, 5]
      ],
      []
    ]
  }
];
