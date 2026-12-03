// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const BACKGROUND = 0xffffffff;

export type ReferenceTile = {
  columnOffset: number;
  rowOffset: number;
  width: number;
  height: number;
  instanceCount: number;
  values: readonly number[];
  validity?: readonly number[];
  noDataValue?: number;
};

export const SEAM_TILES: readonly ReferenceTile[] = [
  {
    columnOffset: 0,
    rowOffset: 1,
    width: 4,
    height: 2,
    instanceCount: 2,
    values: [0, 0, 0, 0, BACKGROUND, BACKGROUND, 1, BACKGROUND]
  },
  {
    columnOffset: 2,
    rowOffset: 1,
    width: 4,
    height: 2,
    instanceCount: 1,
    values: [BACKGROUND, 0, 0, 0, BACKGROUND, BACKGROUND, BACKGROUND, BACKGROUND]
  },
  {
    columnOffset: 4,
    rowOffset: 1,
    width: 4,
    height: 2,
    instanceCount: 1,
    values: [0, 0, 0, 0, BACKGROUND, BACKGROUND, BACKGROUND, BACKGROUND]
  }
];

// The nearest float32 to 5/6 rounds down, so the exact cell ratio is above this threshold.
export const FIVE_OF_SIX_THRESHOLD = Math.fround(5 / 6);
export const FIVE_OF_SIX_TILES: readonly ReferenceTile[] = [
  {
    columnOffset: 0,
    rowOffset: 0,
    width: 6,
    height: 1,
    instanceCount: 1,
    values: [0, 0, 0, 0, 0, 0]
  },
  {
    columnOffset: 0,
    rowOffset: 0,
    width: 6,
    height: 1,
    instanceCount: 1,
    values: [0, 0, 0, 0, 0, BACKGROUND]
  }
];

export const COMPETING_MASK_HOOKS: readonly ReferenceTile[] = [
  {columnOffset: 0, rowOffset: 0, width: 2, height: 1, instanceCount: 2, values: [0, 1]},
  {columnOffset: 0, rowOffset: 0, width: 2, height: 1, instanceCount: 1, values: [0, 0]}
];

export const PORTABLE_SPAN_BOXES = Float32Array.of(
  2 ** -126,
  0,
  2 ** -126 + 2 ** -149,
  2 ** 30,
  0,
  0,
  2 ** -126,
  1
);

export const CHAIN_BOXES = Float32Array.of(0, 0, 3, 2, 1, 0, 4, 2, 2, 0, 5, 2, 0, 0, 3, 2);
export const CHAIN_SCORES = Float32Array.of(0.9, 0.8, 0.7, 0.9);
export const CHAIN_CLASSES = Uint32Array.of(15, 15, 15, 22);

export const SOFT_BOXES = Float32Array.of(0, 0, 3, 2, 1, 0, 4, 2, 10, 0, 13, 2);
export const SOFT_SCORES = Float32Array.of(1, 0.9, 0.6);
export const SOFT_CLASSES = Uint32Array.of(5, 5, 5);

/** Set-based reference in common-grid coordinates, with graph traversal for component membership. */
export function computeMaskReference(
  tiles: readonly ReferenceTile[],
  threshold: number,
  pairCapacity: number
) {
  const observed: Set<string>[] = [];
  const footprints: {tile: number; cells: Set<string>}[] = [];
  let invalidCount = 0;
  for (const [tileIndex, tile] of tiles.entries()) {
    const known = new Set<string>();
    observed.push(known);
    const first = footprints.length;
    for (let local = 0; local < tile.instanceCount; local++) {
      footprints.push({tile: tileIndex, cells: new Set<string>()});
    }
    for (const [index, value] of tile.values.entries()) {
      if (tile.validity?.[index] === 0 || value === tile.noDataValue) continue;
      if (value !== BACKGROUND && value >= tile.instanceCount) {
        invalidCount++;
        continue;
      }
      const column = tile.columnOffset + (index % tile.width);
      const row = tile.rowOffset + Math.floor(index / tile.width);
      const cell = `${column},${row}`;
      known.add(cell);
      if (value !== BACKGROUND) footprints[first + value].cells.add(cell);
    }
  }

  const validThreshold = Number.isFinite(threshold) && threshold >= 0 && threshold <= 1;
  const neighbors = footprints.map(() => [] as number[]);
  let required = 0;
  if (validThreshold) {
    for (const [leftId, left] of footprints.entries()) {
      for (let rightId = leftId + 1; rightId < footprints.length; rightId++) {
        const right = footprints[rightId];
        if (left.tile === right.tile) continue;
        const shared = [...left.cells].filter(cell => right.cells.has(cell)).length;
        const leftKnown = [...left.cells].filter(cell => observed[right.tile].has(cell));
        const rightKnown = [...right.cells].filter(cell => observed[left.tile].has(cell));
        const union = new Set([...leftKnown, ...rightKnown]).size;
        // Binary64 holds the product of a bounded cell count and a float32 threshold exactly.
        if (union === 0 || shared <= union * threshold) continue;
        if (required++ < pairCapacity) {
          neighbors[leftId].push(rightId);
          neighbors[rightId].push(leftId);
        }
      }
    }
  }

  const globalIds = new Array<number>(footprints.length).fill(-1);
  const mergedArea = new Array<number>(footprints.length).fill(0);
  for (const [first] of footprints.entries()) {
    if (globalIds[first] !== -1) continue;
    globalIds[first] = first;
    const members = [first];
    const union = new Set<string>();
    for (const member of members) {
      for (const cell of footprints[member].cells) union.add(cell);
      for (const neighbor of neighbors[member]) {
        if (globalIds[neighbor] !== -1) continue;
        globalIds[neighbor] = first;
        members.push(neighbor);
      }
    }
    for (const member of members) mergedArea[member] = union.size;
  }
  return {
    globalIds,
    mergedArea,
    candidateOverflow: Number(required > pairCapacity),
    invalidCount,
    complete: Number(validThreshold && invalidCount === 0 && required <= pairCapacity)
  };
}
