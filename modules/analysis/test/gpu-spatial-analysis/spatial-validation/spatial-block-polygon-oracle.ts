// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const POLYGON_SAMPLES = Float32Array.of(-7, 3, -7, -5, -7, 4, -7, -4);
export const POLYGON_PREDICTIONS = Float32Array.of(-7, -12, -7, -13, -7, 11, -7, 12);
export const POLYGON_BLOCKS = Uint32Array.of(9, 9, 9, 9);
export const POLYGON_RANGE_SEARCH = {minimumRange: 1, maximumRange: 16, rangeTolerance: 4};
export const POLYGON_WINNING_RANGE = 4.75;
export const POLYGON_FOLDS = [1, 0, 1, 0];

/** Exhaustively test the half-open rectangles of the tiny fixture's integer grid for occupancy. */
export function enumerateBlockRings(
  positions: Float32Array,
  range: number,
  folds: ArrayLike<number>
) {
  const samples = Array.from(folds, (fold, row) => ({
    row,
    fold,
    east: positions[row * 2],
    north: positions[row * 2 + 1]
  }));
  const west = Math.min(...samples.map(sample => sample.east));
  const south = Math.min(...samples.map(sample => sample.north));
  const east = Math.max(...samples.map(sample => sample.east));
  const north = Math.max(...samples.map(sample => sample.north));
  const rings: {source: number; fold: number; vertices: number[]}[] = [];
  for (let column = 0; west + column * range <= east; column++) {
    const left = west + column * range;
    const right = west + (column + 1) * range;
    for (let cellRow = 0; south + cellRow * range <= north; cellRow++) {
      const bottom = south + cellRow * range;
      const top = south + (cellRow + 1) * range;
      const members = samples.filter(
        point =>
          left <= point.east && point.east < right && bottom <= point.north && point.north < top
      );
      if (!members.length) continue;
      if (members.some(member => member.fold !== members[0].fold)) {
        throw new Error('A square has more than one fold');
      }
      rings.push({
        source: members[0].row,
        fold: members[0].fold,
        vertices: [left, bottom, right, bottom, right, top, left, top, left, bottom]
      });
    }
  }
  return rings.sort((first, second) => first.source - second.source);
}
