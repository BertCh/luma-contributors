// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * S2 curve tables: `kIJToPos[orientation][ij]` with `ij = (i << 1) | j`, derived from the S2
 * reference `kPosToIJ` (orientation 0: ij of positions 0..3 is 0, 1, 3, 2; 1: 0, 2, 3, 1; 2: 3, 2,
 * 0, 1; 3: 3, 1, 0, 2) and `kPosToOrientation` (swap mask 1, invert mask 2: 1, 0, 0, 3).
 *
 * @internal
 */
export const S2_POSITION_TO_IJ: readonly (readonly number[])[] = [
  [0, 1, 3, 2],
  [0, 2, 3, 1],
  [3, 2, 0, 1],
  [3, 1, 0, 2]
];
/** S2 `kPosToOrientation`. @internal */
export const S2_POSITION_TO_ORIENTATION: readonly number[] = [1, 0, 0, 3];
