// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Network} from './network-conflation-oracle';

export const SOURCE_ROADS: Network = [
  [
    [0, 0],
    [4, 0],
    [10, 0]
  ],
  [
    [0, 2],
    [10, 2]
  ],
  [
    [20, 0],
    [30, 0]
  ],
  [
    [40, 0],
    [50, 0]
  ],
  [
    [60, 0],
    [64, 0],
    [64, 3],
    [67, 3],
    [67, 0],
    [70, 0]
  ],
  [
    [80, 0],
    [88, 0],
    [82, 0],
    [83, 0],
    [84, 0],
    [90, 0]
  ],
  [
    [80, 1],
    [91, 1]
  ],
  [
    [100, 0],
    [110, 0]
  ]
];

export const TARGET_ROADS: Network = [
  [
    [2, 1],
    [6, 1],
    [8, 1]
  ],
  [
    [29, 0.5],
    [21, 0.5]
  ],
  [
    [45, -3],
    [45, 3]
  ],
  [
    [60, 0.5],
    [70, 0.5]
  ],
  [
    [80, 0.5],
    [92, 0.5]
  ],
  [
    [101, 0],
    [109, 2]
  ],
  [
    [3, 0.5],
    [5, 0.5]
  ],
  [],
  [
    [120, 0],
    [120, 0]
  ]
];
