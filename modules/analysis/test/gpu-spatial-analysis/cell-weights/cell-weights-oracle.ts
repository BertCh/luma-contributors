// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {cellToBoundary, cellToCenterChild, gridDisk, isValidCell} from 'h3-js';
import type {GPUCellWeightsProps} from '../../../src/gpu-spatial-analysis/cell-weights/index';

export const PENTAGON_CELL = '837e00fffffffff';
export const ISLAND_CELL = '832834fffffffff';
const FIRST_BORDER_CELL = '837e02fffffffff';
const SECOND_BORDER_CELL = '837e04fffffffff';

// Two nonadjacent rim cells of the pentagon form a two-hop path through it. The SF cell is isolated.
export const BORDER_CELLS = [SECOND_BORDER_CELL, ISLAND_CELL, PENTAGON_CELL, FIRST_BORDER_CELL];
export const SHUFFLED_PENTAGON_DISK = [
  '837e06fffffffff',
  ISLAND_CELL,
  PENTAGON_CELL,
  FIRST_BORDER_CELL,
  '837e05fffffffff',
  SECOND_BORDER_CELL,
  '837e03fffffffff'
];
export const MISSING_BRIDGE_CELLS = [SECOND_BORDER_CELL, ISLAND_CELL, FIRST_BORDER_CELL];
/**
 * In the checked-in Python h3 grid-path fixture this origin reaches the last cell in nine steps.
 * Its penultimate path cell is exactly eight steps from the origin and one step from the last.
 */
export const RADIUS_BOUNDARY_CELLS = ['83f363fffffffff', '83f325fffffffff', '83f324fffffffff'];
export const RADIX_FIRST_DUPLICATE_CELLS = [
  PENTAGON_CELL,
  SECOND_BORDER_CELL,
  ...Array<string>(510).fill('0'),
  PENTAGON_CELL
];

/** All six resolution-nine IDs share the high word. Their low words distinguish the cells. */
export function getLowWordFixture(): string[] {
  const center = cellToCenterChild(PENTAGON_CELL, 9);
  return gridDisk(center, 1).sort().reverse();
}

type OracleOptions = Pick<
  GPUCellWeightsProps,
  'radius' | 'includeSelf' | 'normalization' | 'duplicatePolicy'
>;

/** Uses H3's native disk and a host map, with no sorted-key search or fixed-stride GPU scratch. */
export function computeCellWeightsOracle(
  cells: readonly string[],
  capacity: number,
  options: OracleOptions = {}
) {
  const {
    radius = 1,
    includeSelf = false,
    normalization = 'binary',
    duplicatePolicy = 'exclude'
  } = options;
  const canonicalCells = cells.map(cell => BigInt.asUintN(64, BigInt(`0x${cell}`)).toString(16));
  const groups = new Map<string, number[]>();
  for (const [row, cell] of canonicalCells.entries()) {
    if (!isValidCell(cell)) continue;
    const members = groups.get(cell) ?? [];
    members.push(row);
    groups.set(cell, members);
  }
  const accepted = new Map<string, number>();
  for (const [cell, members] of groups) {
    if (duplicatePolicy === 'first' || members.length === 1) {
      accepted.set(cell, members[0]);
    }
  }
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  let requiredCount = 0;
  for (const [row, cell] of canonicalCells.entries()) {
    const membership =
      accepted.get(cell) === row ? new Set(gridDisk(cell, radius)) : new Set<string>();
    const destinations = canonicalCells.flatMap((candidate, candidateRow) => {
      const isNeighbor =
        accepted.get(candidate) === candidateRow &&
        membership.has(candidate) &&
        (includeSelf || candidateRow !== row);
      return isNeighbor ? [candidateRow] : [];
    });
    requiredCount += destinations.length;
    const retained = destinations.slice(0, capacity - neighbors.length);
    neighbors.push(...retained);
    weights.push(
      ...retained.map(() => (normalization === 'row' ? Math.fround(1 / retained.length) : 1))
    );
    offsets.push(neighbors.length);
  }
  const overflow = Number(requiredCount > capacity);
  const invalidCount = cells.length - accepted.size;
  return {
    offsets,
    neighbors,
    weights,
    costs: neighbors.map(() => 1),
    status: {
      count: neighbors.length,
      requiredCount,
      overflow,
      invalidCount,
      complete: Number(!overflow && !invalidCount)
    }
  };
}

/** Independent shared-polygon-edge criterion, as used by libpysal Rook. */
export function getPolygonRookRows(cells: readonly string[]): number[][] {
  const boundaries = cells.map(cell => cellToBoundary(cell));
  type Vertex = (typeof boundaries)[number][number];
  const sameVertex = (first: Vertex, second: Vertex) =>
    Math.abs(first[0] - second[0]) <= 1e-10 && Math.abs(first[1] - second[1]) <= 1e-10;
  return boundaries.map((boundary, row) =>
    boundaries.flatMap((other, otherRow) => {
      if (row === otherRow) return [];
      const sharesEdge = boundary.some((start, index) => {
        const end = boundary[(index + 1) % boundary.length];
        return other.some((otherStart, otherIndex) => {
          const otherEnd = other[(otherIndex + 1) % other.length];
          return (
            (sameVertex(start, otherStart) && sameVertex(end, otherEnd)) ||
            (sameVertex(start, otherEnd) && sameVertex(end, otherStart))
          );
        });
      });
      return sharesEdge ? [otherRow] : [];
    })
  );
}
