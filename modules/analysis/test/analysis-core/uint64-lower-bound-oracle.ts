// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const SORTED_UINT64_KEYS = [
  2n,
  0x00000000ffffffffn,
  0x0000000100000000n,
  0x0000000100000000n,
  0x0000000100000002n,
  0x8000000000000000n,
  0xffffffffffffffffn,
  0xffffffffffffffffn
] as const;

// Pin each answer independently of the CPU search and GPU word comparisons.
export const UINT64_LOWER_BOUND_CASES = [
  {first: 0, last: 0, key: 0xffffffffffffffffn, expected: 0},
  {first: 5, last: 5, key: 0n, expected: 5},
  {first: 6, last: 3, key: 0n, expected: 6},
  {first: 0, last: 8, key: 0n, expected: 0},
  {first: 0, last: 8, key: 0x00000000ffffffffn, expected: 1},
  {first: 0, last: 8, key: 0x0000000100000000n, expected: 2},
  {first: 0, last: 8, key: 0x0000000100000001n, expected: 4},
  {first: 0, last: 8, key: 0x0000000100000002n, expected: 4},
  {first: 0, last: 8, key: 0x8000000000000000n, expected: 5},
  {first: 0, last: 8, key: 0xfffffffffffffffen, expected: 6},
  {first: 0, last: 8, key: 0xffffffffffffffffn, expected: 6},
  {first: 3, last: 7, key: 0x0000000100000000n, expected: 3},
  {first: 0, last: 5, key: 0xffffffffffffffffn, expected: 5},
  {first: 1, last: 5, key: 0n, expected: 1}
] as const;

/** Independent lower bound on native unsigned BigInts. */
export function computeUint64LowerBoundOnCPU(
  keys: readonly bigint[],
  first: number,
  last: number,
  key: bigint
): number {
  let remaining = Math.max(last - first, 0);
  let position = first;
  while (remaining > 0) {
    const half = Math.floor(remaining / 2);
    if (keys[position + half] < key) {
      position += half + 1;
      remaining -= half + 1;
    } else {
      remaining = half;
    }
  }
  return position;
}
