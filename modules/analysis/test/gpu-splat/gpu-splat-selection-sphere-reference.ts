// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Position = readonly [number, number, number];

type SelectionRow = {
  position: Position;
  mask: number;
  opacity: number;
};

export const SPHERE_SUBNORMAL_DISPLACEMENT = 2 ** -140;
export const SIGNED_ZERO_SPHERE_CENTER = [-0, 1, 0] as const;
export const SUBNORMAL_SPHERE_CENTER = [SPHERE_SUBNORMAL_DISPLACEMENT, 1, 0] as const;
export const ADJACENT_SUBNORMAL_SPHERE_CENTER = [
  SPHERE_SUBNORMAL_DISPLACEMENT + 2 ** -149,
  1,
  0
] as const;

/** All rows have quarter-unit scales and identity rotations. */
export const SPHERE_SELECTION_ROWS = [
  {position: [0, 1, -0], mask: 7, opacity: 0.5},
  {position: [0, 1, -0], mask: 1, opacity: 0.5},
  {position: SUBNORMAL_SPHERE_CENTER, mask: 7, opacity: 0.5},
  {position: [-SPHERE_SUBNORMAL_DISPLACEMENT, 1, 0], mask: 7, opacity: 0.5},
  {position: [0, 1, SPHERE_SUBNORMAL_DISPLACEMENT], mask: 7, opacity: 0.5},
  {position: SIGNED_ZERO_SPHERE_CENTER, mask: 0, opacity: 0.5},
  {position: SIGNED_ZERO_SPHERE_CENTER, mask: 7, opacity: 2},
  {position: SIGNED_ZERO_SPHERE_CENTER, mask: 1, opacity: 2},
  {position: [0, 1.25, 0], mask: 7, opacity: 0.5},
  {position: [0, 1.5, 0], mask: 7, opacity: 0.5},
  {position: [0, 1.75, 0], mask: 7, opacity: 0.5},
  {position: ADJACENT_SUBNORMAL_SPHERE_CENTER, mask: 7, opacity: 0.5}
] as const satisfies readonly SelectionRow[];

/** The replay masks both opacity-2 rows while keeping other scene columns fixed. */
export const SPHERE_SELECTION_REPLAY_ROWS = SPHERE_SELECTION_ROWS.map(row =>
  row.opacity === 2 ? {...row, mask: 0} : row
);

/** JavaScript numeric equality is exact on float32 values and equates the two zero signs. */
export function selectZeroRadiusSphereRowsOnCPU(rows: readonly SelectionRow[], center: Position) {
  const [centerX, centerY, centerZ] = center.map(Math.fround);
  const mask = new Array<number>(rows.length).fill(0);
  let keptCount = 0;
  let invalidCount = 0;
  for (const [rowIndex, row] of rows.entries()) {
    if (row.mask === 0) {
      continue;
    }
    const [positionX, positionY, positionZ] = row.position.map(Math.fround);
    const opacity = Math.fround(row.opacity);
    if (
      !Number.isFinite(positionX) ||
      !Number.isFinite(positionY) ||
      !Number.isFinite(positionZ) ||
      !Number.isFinite(opacity) ||
      opacity < 0 ||
      opacity > 1
    ) {
      invalidCount++;
      continue;
    }
    if (positionX === centerX && positionY === centerY && positionZ === centerZ) {
      mask[rowIndex] = 1;
      keptCount++;
    }
  }
  return {mask, keptCount, invalidCount};
}
