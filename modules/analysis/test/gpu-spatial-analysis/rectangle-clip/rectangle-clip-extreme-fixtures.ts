// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const LARGE = 2 ** 25;
const HUGE = 2 ** 120;
const SMALL = 2 ** -100;
const MINIMUM_NORMAL = 2 ** -126;
const OUTSIDE = -(2 ** -30);
const RECTANGLE = [0, -1, 1, 1];

export const TIED_FACE_LINE_FIXTURE = {
  name: 'rounded face tie at the left corner',
  positions: [-1, -1, 1, 1 + 2 ** -23],
  bounds: [0, 0, 2, 2],
  pieces: [[0, 2 ** -24, 1, 1 + 2 ** -23]]
};

export const EXTREME_LINE_FIXTURES = [
  ...[LARGE, 2 * LARGE].map(extent => ({
    name: `01 horizontal interval across ±${extent}`,
    positions: [-extent, 0.25, extent, 0.25],
    bounds: RECTANGLE,
    pieces: [[0, 0.25, 1, 0.25]]
  })),
  {
    name: '02 diagonal enters through the bottom and leaves on the right',
    positions: [-LARGE, -LARGE, LARGE, LARGE],
    bounds: [-2, -1, 1, 2],
    pieces: [[-1, -1, 1, 1]]
  },
  {
    name: '02 diagonal with a nonrepresentable displacement',
    positions: [-(2 ** 127), -(2 ** 127), 2 ** 127, 2 ** 127],
    bounds: [-2, -1, 1, 2],
    pieces: [[-1, -1, 1, 1]]
  },
  {
    name: '02 diagonal spanning more than 200 binary orders from its boundaries',
    positions: [-HUGE, -HUGE, HUGE, HUGE],
    bounds: [-2 * SMALL, -SMALL, SMALL, 2 * SMALL],
    pieces: [[-SMALL, -SMALL, SMALL, SMALL]]
  },
  {
    name: '03 entry rounds to the terminal endpoint parameter',
    positions: [-LARGE, 0.25, 1, 0.25],
    bounds: RECTANGLE,
    pieces: [[0, 0.25, 1, 0.25]]
  },
  {
    name: '04 entry rounds to the initial endpoint parameter',
    positions: [OUTSIDE, 0, HUGE, 0],
    bounds: RECTANGLE,
    pieces: [[0, 0, 1, 0]]
  },
  {
    name: '05 separate pieces on either side of an outside fix',
    positions: [HUGE, 0, OUTSIDE, 0, HUGE, 0],
    bounds: [0, -1, HUGE, 1],
    pieces: [
      [HUGE, 0, 0, 0],
      [0, 0, HUGE, 0]
    ]
  },
  {
    name: '07 underflowed crossing parameter with a zero free-coordinate anchor',
    positions: [SMALL, 0, HUGE, HUGE],
    bounds: [0, 0, 2 * SMALL, 4 * SMALL],
    pieces: [[SMALL, 0, 2 * SMALL, SMALL]]
  },
  {
    name: '07 underflowed crossing parameter with a nonzero free-coordinate anchor',
    positions: [SMALL, 2 * SMALL, HUGE, HUGE],
    bounds: [0, 0, 2 * SMALL, 4 * SMALL],
    pieces: [[SMALL, 2 * SMALL, 2 * SMALL, 3 * SMALL]]
  },
  {
    name: '01 exact corner touch',
    positions: [-LARGE, -LARGE, LARGE, LARGE],
    bounds: [0, -1, 1, 0],
    pieces: []
  },
  {
    name: '01 corner miss with equal rounded parameters',
    positions: [-LARGE, -LARGE, LARGE, LARGE],
    bounds: [0, -2, 1, -1],
    pieces: []
  },
  {
    name: '01 exact midpoint and the next crossing above it round to different words',
    positions: [-LARGE, 1, LARGE, 1 + 2 ** -23],
    bounds: [0, 0, 1, 2],
    pieces: [[0, 1, 1, 1 + 2 ** -23]]
  },
  {
    name: 'ULP positive lower bound erased by rounded subtraction',
    positions: [-1, 0, 2, 0],
    bounds: [2 ** -25, -1, 1, 1],
    pieces: [[2 ** -25, 0, 1, 0]]
  },
  TIED_FACE_LINE_FIXTURE,
  {
    name: 'subnormal endpoint with a normal clipping interval',
    positions: [MINIMUM_NORMAL / 2, 0, 2 * MINIMUM_NORMAL, 1],
    bounds: [MINIMUM_NORMAL, 0, 2 * MINIMUM_NORMAL, 3 / 8],
    pieces: [[MINIMUM_NORMAL, 1 / 3, (17 / 16) * MINIMUM_NORMAL, 3 / 8]]
  },
  {
    name: 'subnormal endpoint where the rounded parameter shifts the free word',
    positions: [MINIMUM_NORMAL / 2, 0, 2 * MINIMUM_NORMAL, 5],
    bounds: [MINIMUM_NORMAL, 0, 2 * MINIMUM_NORMAL, 8],
    pieces: [[MINIMUM_NORMAL, 5 / 3, 2 * MINIMUM_NORMAL, 5]]
  },
  {
    name: 'finite displacement above the specified division range',
    positions: [0, 0, 3 * 2 ** 125, 5],
    bounds: [0, -1, 2 ** 125, 8],
    pieces: [[0, 0, 2 ** 125, 5 / 3]]
  },
  {
    name: 'missing terminal fix',
    positions: [0, 0, NaN, 0],
    bounds: [-1, -1, 1, 1],
    pieces: []
  },
  {
    name: 'missing middle fix between two isolated vertices',
    positions: [0, 0, NaN, 0, 1, 0],
    bounds: [-1, -1, 1, 1],
    pieces: []
  },
  {
    name: 'nonfinite middle fix between two finite pieces',
    positions: [0, 0, 0.5, 0, Infinity, 0, 0.75, 0, 1, 0],
    bounds: [-1, -1, 1, 1],
    pieces: [
      [0, 0, 0.5, 0],
      [0.75, 0, 1, 0]
    ]
  }
];

export const EXTREME_POLYGON_FIXTURES = [
  ...[
    {extent: LARGE, bound: 1},
    {extent: 1, bound: 2 ** -25}
  ].map(({extent, bound}) => ({
    name: `06 triangle with extent ${extent} and face ${bound}`,
    positions: [-extent, -extent, extent, extent, extent, -extent],
    bounds: [bound, -extent, extent, extent],
    forward: [bound, -extent, bound, bound, extent, extent, extent, -extent],
    reverse: [bound, -extent, extent, -extent, extent, extent, bound, bound]
  })),
  {
    name: 'empty ring slot for a missing polygon vertex',
    positions: [-1, -1, NaN, 1, 1, -1],
    bounds: [-1, -1, 1, 1],
    forward: [],
    reverse: []
  }
];

export function reverseClipCoordinates(coordinates: readonly number[]): number[] {
  const reversed: number[] = [];
  for (let index = coordinates.length - 2; index >= 0; index -= 2) {
    reversed.push(coordinates[index], coordinates[index + 1]);
  }
  return reversed;
}
