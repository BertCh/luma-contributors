// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BLOCK_POLYGON_VERTEX_COUNT,
  MISSING_BLOCK_POLYGON_FOLD,
  type GPUSpatialBlockPolygonStatus
} from './spatial-block-polygon-parameters';

export type CPUSpatialBlockPolygonResult = {
  geometry: {
    kind: 'polygons';
    positions: Float32Array;
    featureOffsets: Uint32Array;
    polygonOffsets: Uint32Array;
    ringOffsets: Uint32Array;
  };
  sourceFeatureRows: Uint32Array;
  foldIds: Uint32Array;
  status: Record<keyof GPUSpatialBlockPolygonStatus, Uint32Array>;
};

/** A cell from the CPU winner in first-sample order. */
export type SpatialBlockPolygonCell = {
  column: number;
  row: number;
  members: number[];
};

export function getSpatialBlockPolygonsOnCPU(
  capacity: number,
  success: boolean,
  range: number,
  origin: readonly [number, number],
  samplePositions: Float32Array,
  folds: Uint32Array,
  cells: Iterable<SpatialBlockPolygonCell>
): CPUSpatialBlockPolygonResult {
  const positions = new Float32Array(2 * BLOCK_POLYGON_VERTEX_COUNT * capacity);
  const sourceFeatureRows = new Uint32Array(capacity).fill(MISSING_BLOCK_POLYGON_FOLD);
  const foldIds = new Uint32Array(capacity).fill(MISSING_BLOCK_POLYGON_FOLD);
  let requiredCount = 0;
  let unresolvedCount = 0;
  for (const {column, row, members} of cells) {
    const west = Math.fround(origin[0] + column * range);
    const east = Math.fround(origin[0] + (column + 1) * range);
    const south = Math.fround(origin[1] + row * range);
    const north = Math.fround(origin[1] + (row + 1) * range);
    if (
      ![west, east, south, north].every(Number.isFinite) ||
      east <= west ||
      north <= south ||
      members.some(member => {
        const sampleEast = samplePositions[2 * member];
        const sampleNorth = samplePositions[2 * member + 1];
        return !(
          west <= sampleEast &&
          sampleEast < east &&
          south <= sampleNorth &&
          sampleNorth < north
        );
      })
    ) {
      unresolvedCount++;
      continue;
    }
    const slot = requiredCount++;
    if (slot >= capacity) continue;
    positions.set(
      [west, south, east, south, east, north, west, north, west, south],
      2 * BLOCK_POLYGON_VERTEX_COUNT * slot
    );
    sourceFeatureRows[slot] = members[0];
    foldIds[slot] = folds[members[0]];
  }
  const overflow = requiredCount > capacity;
  const count = Math.min(requiredCount, capacity);
  return {
    geometry: {
      kind: 'polygons',
      positions,
      featureOffsets: Uint32Array.from({length: capacity + 1}, (_, index) =>
        Math.min(index, count)
      ),
      polygonOffsets: Uint32Array.from({length: capacity + 1}, (_, index) =>
        Math.min(index, count)
      ),
      ringOffsets: Uint32Array.from(
        {length: capacity + 1},
        (_, index) => BLOCK_POLYGON_VERTEX_COUNT * Math.min(index, count)
      )
    },
    sourceFeatureRows,
    foldIds,
    status: {
      count: Uint32Array.of(count),
      requiredCount: Uint32Array.of(requiredCount),
      overflow: Uint32Array.of(Number(overflow)),
      complete: Uint32Array.of(Number(success && !overflow && unresolvedCount === 0)),
      unresolvedCount: Uint32Array.of(unresolvedCount)
    }
  };
}
