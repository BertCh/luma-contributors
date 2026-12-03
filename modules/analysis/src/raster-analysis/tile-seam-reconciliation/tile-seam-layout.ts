// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TILE_SEAM_NEIGHBOR_BITS} from './tile-seam-evidence';

export type SeamTileLayout = {
  tileIndex: number;
  pixelBounds: GPURasterPixelBounds;
  width: number;
  height: number;
  /** Start of the tile in graph scratch, in cells. */
  cellOffset: number;
};

export type SeamSegment = {
  firstTileIndex: number;
  secondTileIndex: number;
  directionBit: number;
  firstCell: number;
  secondCell: number;
  firstStride: number;
  secondStride: number;
  length: number;
  pairOffset: number;
};

/** Sweep the rectangle endpoints over compressed row intervals. Exits precede entries at x ties. */
export function validateDisjointSeamTiles(id: string, tiles: readonly SeamTileLayout[]): void {
  const rowEndpoints = [
    ...new Set(tiles.flatMap(tile => [tile.pixelBounds[1], tile.pixelBounds[3]]))
  ].sort((first, second) => first - second);
  const rowRanks = new Map(rowEndpoints.map((row, rank) => [row, rank]));
  const owners = new Int32Array(rowEndpoints.length - 1).fill(-1);
  const events = tiles.flatMap(tile => [
    {column: tile.pixelBounds[0], entering: true, tile},
    {column: tile.pixelBounds[2], entering: false, tile}
  ]);
  events.sort(
    (first, second) =>
      first.column - second.column || Number(first.entering) - Number(second.entering)
  );

  for (const {entering, tile} of events) {
    const first = rowRanks.get(tile.pixelBounds[1])!;
    const end = rowRanks.get(tile.pixelBounds[3])!;
    for (let rank = first; rank < end; rank++) {
      const owner = owners[rank];
      validateRequirement(
        id,
        !entering || owner === -1,
        `tiles[${tile.tileIndex}].pixelBounds must not overlap tiles[${owner}].pixelBounds`
      );
      owners[rank] = entering ? tile.tileIndex : -1;
    }
  }
}

type TileSide = {tile: SeamTileLayout; start: number; end: number};

/** Index only opposing sides on the same grid line and intersect their shifted intervals. */
export function getSeamSegments(
  tiles: readonly SeamTileLayout[],
  connectivity: 4 | 8
): SeamSegment[] {
  const leftSides = getTileSideIndex(tiles, 0, 1);
  const rightSides = getTileSideIndex(tiles, 2, 1);
  const topSides = getTileSideIndex(tiles, 1, 0);
  const bottomSides = getTileSideIndex(tiles, 3, 0);
  const seams: SeamSegment[] = [];
  let pairOffset = 0;

  const appendColumnSeams = (columnDelta: 1 | -1, rowDelta: 0 | 1) => {
    const firstSides = columnDelta === 1 ? rightSides : leftSides;
    const secondSides = columnDelta === 1 ? leftSides : rightSides;
    intersectTileSides(firstSides, secondSides, rowDelta, (first, second, start, length) => {
      const firstColumn = columnDelta === 1 ? first.width - 1 : 0;
      const secondColumn = columnDelta === 1 ? 0 : second.width - 1;
      seams.push({
        firstTileIndex: first.tileIndex,
        secondTileIndex: second.tileIndex,
        directionBit:
          rowDelta === 0
            ? GPU_TILE_SEAM_NEIGHBOR_BITS.east
            : columnDelta === 1
              ? GPU_TILE_SEAM_NEIGHBOR_BITS.southeast
              : GPU_TILE_SEAM_NEIGHBOR_BITS.southwest,
        firstCell: first.cellOffset + (start - first.pixelBounds[1]) * first.width + firstColumn,
        secondCell:
          second.cellOffset +
          (start + rowDelta - second.pixelBounds[1]) * second.width +
          secondColumn,
        firstStride: first.width,
        secondStride: second.width,
        length,
        pairOffset
      });
      pairOffset += length;
    });
  };
  const appendRowSeams = (columnDelta: -1 | 0 | 1) => {
    intersectTileSides(bottomSides, topSides, columnDelta, (first, second, start, length) => {
      // A corner pair already belongs to the column-side pass for the same forward direction.
      if (
        (columnDelta === 1 && first.pixelBounds[2] === second.pixelBounds[0]) ||
        (columnDelta === -1 && first.pixelBounds[0] === second.pixelBounds[2])
      )
        return;
      seams.push({
        firstTileIndex: first.tileIndex,
        secondTileIndex: second.tileIndex,
        directionBit:
          columnDelta === 0
            ? GPU_TILE_SEAM_NEIGHBOR_BITS.south
            : columnDelta === 1
              ? GPU_TILE_SEAM_NEIGHBOR_BITS.southeast
              : GPU_TILE_SEAM_NEIGHBOR_BITS.southwest,
        firstCell:
          first.cellOffset + (first.height - 1) * first.width + start - first.pixelBounds[0],
        secondCell: second.cellOffset + start + columnDelta - second.pixelBounds[0],
        firstStride: 1,
        secondStride: 1,
        length,
        pairOffset
      });
      pairOffset += length;
    });
  };

  appendColumnSeams(1, 0);
  appendRowSeams(0);
  if (connectivity === 8) {
    appendColumnSeams(1, 1);
    appendColumnSeams(-1, 1);
    appendRowSeams(1);
    appendRowSeams(-1);
  }
  return seams;
}

function getTileSideIndex(
  tiles: readonly SeamTileLayout[],
  side: 0 | 1 | 2 | 3,
  interval: 0 | 1
): Map<number, TileSide[]> {
  const byCoordinate = new Map<number, TileSide[]>();
  for (const tile of tiles) {
    const coordinate = tile.pixelBounds[side];
    const intervals = byCoordinate.get(coordinate) ?? [];
    intervals.push({tile, start: tile.pixelBounds[interval], end: tile.pixelBounds[interval + 2]});
    byCoordinate.set(coordinate, intervals);
  }
  for (const intervals of byCoordinate.values()) {
    intervals.sort((first, second) => first.start - second.start);
  }
  return byCoordinate;
}

function intersectTileSides(
  firstSides: ReadonlyMap<number, readonly TileSide[]>,
  secondSides: ReadonlyMap<number, readonly TileSide[]>,
  shift: number,
  emit: (first: SeamTileLayout, second: SeamTileLayout, start: number, length: number) => void
): void {
  for (const [coordinate, firstIntervals] of firstSides) {
    const secondIntervals = secondSides.get(coordinate);
    if (!secondIntervals) continue;
    let firstIndex = 0;
    let secondIndex = 0;
    while (firstIndex < firstIntervals.length && secondIndex < secondIntervals.length) {
      const first = firstIntervals[firstIndex];
      const second = secondIntervals[secondIndex];
      const shiftedEnd = second.end - shift;
      const start = Math.max(first.start, second.start - shift);
      const end = Math.min(first.end, shiftedEnd);
      if (start < end) emit(first.tile, second.tile, start, end - start);
      if (first.end <= shiftedEnd) firstIndex++;
      if (shiftedEnd <= first.end) secondIndex++;
    }
  }
}
