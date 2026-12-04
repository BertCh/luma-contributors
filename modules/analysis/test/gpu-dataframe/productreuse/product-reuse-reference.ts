// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {replayFloatWindows} from '../streaming-window-float/streaming-window-float-oracle';

export const WINDOW_OBSERVATIONS = [
  [1.5, -0.5, 2],
  [-(2 ** 60), 0.75, 2 ** 60],
  [-0, 0, 0],
  [2 ** -75, 0, 0],
  [2 ** -75, -(2 ** -75), -(2 ** -149)],
  [1, 2 ** -24, 0],
  [1 + 2 ** -23, 0, 0]
] as const;

const ADJACENT_SPACING = 2 ** -23;

// Four cyclic face samples followed by the level.
export const VOLUME_SADDLES = [
  [-(1 + ADJACENT_SPACING), 1, -(1 - ADJACENT_SPACING), 1, 0],
  [-0.5, 1.5 + ADJACENT_SPACING, -0.5, 1.5 - ADJACENT_SPACING, 0.5],
  [-0, 2, 0, 2, 1],
  [-3, 1, -2, 1, 0]
] as const;

const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
// At the maximum grid size with two samples on each other axis, this is twice the last index.
export const VOLUME_FACTOR = 2 ** 22 - 2;
export const VOLUME_CARRY_FACTOR = 131074;

// Each row has two operands, an integer factor and a subtraction flag.
export const VOLUME_PRODUCTS = [
  [
    [1, -2, 3, 0],
    [4, 1, 2, 0],
    [1, -1, 0, 0]
  ],
  [
    [MAXIMUM_FLOAT32, MAXIMUM_FLOAT32, VOLUME_FACTOR, 0],
    [MAXIMUM_FLOAT32, MAXIMUM_FLOAT32, VOLUME_FACTOR, 1],
    [-(2 ** -149), 1, 1, 1]
  ],
  [
    [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, VOLUME_FACTOR, 0],
    [2 ** -149, 2 ** -149, 1, 0],
    [-0, MAXIMUM_FLOAT32, 7, 0]
  ],
  [
    // The upper partial product has low word 0xfffffffe. Adding the high word of the lower
    // partial overflows the middle word and must increment the high word.
    [2 - 2 ** -23, 2 - 2 ** -23, VOLUME_CARRY_FACTOR, 0],
    [0, 1, 1, 0],
    [0, 1, 1, 0]
  ]
] as const;

/** Rebuild each window from its observations before rounding either statistic. */
export function getWindowWords(): number[] {
  const [frame] = replayFloatWindows(
    [
      {
        start: 0n,
        end: 2n,
        resetWord: 1,
        groups: WINDOW_OBSERVATIONS.map(group =>
          group.map((value, row) => [BigInt(row), value] as const)
        )
      }
    ],
    3,
    3
  );
  return frame.groups.flatMap(({sum, sumOfSquares}) => [sum, sumOfSquares]);
}

function getFloat32Units(value: number): bigint {
  // Scaling a represented binary32 by a power of two is exact in binary64 here.
  return BigInt(Math.fround(value) * 2 ** 149);
}

export function getVolumeSaddleDecisions(): number[] {
  return VOLUME_SADDLES.map(([first, second, third, fourth, isovalue]) => {
    const level = getFloat32Units(isovalue);
    const firstDiagonal = (getFloat32Units(first) - level) * (getFloat32Units(third) - level);
    const secondDiagonal = (getFloat32Units(second) - level) * (getFloat32Units(fourth) - level);
    return Number(firstDiagonal >= secondDiagonal);
  });
}

export function getVolumeProductSums(): bigint[] {
  return VOLUME_PRODUCTS.map(terms =>
    terms.reduce<bigint>((sum, [first, second, factor, subtract]) => {
      const product = getFloat32Units(first) * getFloat32Units(second) * BigInt(factor);
      return sum + (subtract ? -product : product);
    }, 0n)
  );
}
