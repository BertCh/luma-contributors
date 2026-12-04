// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {s2CellFromFaceIJ, s2CellToFaceIJ} from '../cell-indexing/cell-indexing-oracle';

export const S2_SUM_SCALE = 4;

export type S2AggregationRow = {key: bigint; value: number; mask?: number};

type S2Group = {
  key: bigint;
  rowCount: number;
  fixedPointSum: bigint;
  minimum: number;
  maximum: number;
};

/** Decode the source's grid coordinates, take the coarser square, then encode that S2 cell. */
export function getS2AggregationParent(key: bigint, resolution: number): bigint | undefined {
  const face = key >> 61n;
  // Legal marker positions are exactly the even bits 0 through 60.
  if (face < 0n || face >= 6n || (key & -key & 0x1555555555555555n) === 0n) return undefined;
  const {i: column, j: row, level} = s2CellToFaceIJ(key);
  if (level < resolution) return undefined;
  const parentWidthInSourceCells = 2 ** (level - resolution);
  const parentWidthInLeaves = 2 ** (30 - resolution);
  return s2CellFromFaceIJ(
    Number(face),
    Math.floor(column / parentWidthInSourceCells) * parentWidthInLeaves,
    Math.floor(row / parentWidthInSourceCells) * parentWidthInLeaves,
    resolution
  );
}

/** Group test rows whose finite values are exactly representable at S2_SUM_SCALE. */
export function aggregateS2RowsOnCPU(
  rows: readonly S2AggregationRow[],
  resolution: number
): S2Group[] {
  const groups = new Map<bigint, S2Group>();
  for (const {key, value, mask} of rows) {
    if (mask === 0 || !Number.isFinite(value)) continue;
    const parent = getS2AggregationParent(key, resolution);
    if (parent === undefined) continue;
    const fixedPointValue = BigInt(value * S2_SUM_SCALE);
    const group = groups.get(parent);
    if (!group) {
      groups.set(parent, {
        key: parent,
        rowCount: 1,
        fixedPointSum: fixedPointValue,
        minimum: value,
        maximum: value
      });
      continue;
    }
    group.rowCount++;
    group.fixedPointSum += fixedPointValue;
    group.minimum = Math.min(group.minimum, value);
    group.maximum = Math.max(group.maximum, value);
  }
  return Array.from(groups.values()).sort((left, right) => (left.key < right.key ? -1 : 1));
}

/** Cells on opposite sides of each face, including both sides of the shared face 0/1 edge. */
export function getS2BoundaryRows(): S2AggregationRow[] {
  const lastLeaf = 2 ** 30 - 1;
  const rows = [5, 0, 4, 1, 3, 2].flatMap(face =>
    [
      [lastLeaf, 1],
      [0, 0],
      [lastLeaf, 0],
      [0, 1]
    ].map(([column, row], index) => ({
      key: s2CellFromFaceIJ(face, column, row, 30),
      value: face - 2.5 + index * 0.25
    }))
  );
  return [
    ...rows,
    {key: rows[1].key, value: -5, mask: 7},
    {key: rows[6].key, value: 9},
    {key: rows[3].key, value: 100, mask: 0},
    {key: rows[5].key, value: NaN},
    {key: 0n, value: 23},
    {key: 2n, value: 29},
    {key: 0xc000000000000001n, value: 31},
    {key: 0xffffffffffffffffn, value: 37}
  ];
}

/** Arrow-compatible low/high words by default, including signed sums in two's complement. */
export function packS2Words(keys: readonly bigint[], highLow = false): Uint32Array {
  return Uint32Array.from(
    keys.flatMap(key => {
      const low = Number(BigInt.asUintN(32, key));
      const high = Number(BigInt.asUintN(32, key >> 32n));
      return highLow ? [high, low] : [low, high];
    })
  );
}
