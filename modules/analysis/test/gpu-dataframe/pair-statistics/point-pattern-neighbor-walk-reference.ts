// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_NEIGHBOR = 0xffffffff;
export const POINT_PATTERN_WALK_BOUNDS = [0, 0, 8, 4] as const;
export const POINT_PATTERN_WALK_POSITIONS = Float32Array.of(
  2,
  0, // lower-ID tied neighbor in the next ring
  0,
  0, // higher-ID tied neighbor in the focus cell
  1,
  0, // focus of the tie
  1,
  0, // masked coincident point
  8,
  0, // maximum x, first coincident point
  8,
  4, // maximum x and y
  9,
  0, // outside the window
  NaN,
  0, // nonfinite
  8,
  0 // maximum x, second coincident point
);
export const POINT_PATTERN_WALK_MASK = Uint32Array.of(1, 1, 1, 0, 7, 1, 1, 1, 1);
export const POINT_PATTERN_OVERFLOW_BOUNDS = [-3e19, 0, 3e19, 1] as const;
export const POINT_PATTERN_OVERFLOW_POSITIONS = Float32Array.of(
  0,
  0,
  1,
  0,
  2e19,
  0,
  3e19,
  0,
  -3e19,
  0
);

/** Exhaustive reference in input-row order. No cell arithmetic enters the result. */
export function getPointPatternNeighborsByEnumeration(
  positions: Float32Array,
  bounds: readonly [number, number, number, number],
  mask?: Uint32Array
) {
  const [minimumX, minimumY, maximumX, maximumY] = bounds.map(Math.fround);
  const rows = Array.from({length: positions.length / 2}, (_, row) => row);
  const includedRows = rows.filter(row => {
    const x = positions[2 * row];
    const y = positions[2 * row + 1];
    return (
      (mask === undefined || mask[row] !== 0) &&
      x >= minimumX &&
      x <= maximumX &&
      y >= minimumY &&
      y <= maximumY
    );
  });
  const neighborIds = rows.map(() => MISSING_NEIGHBOR);
  const neighborDistances = rows.map(() => Number.NaN);
  for (const row of includedRows) {
    const candidates = includedRows
      .filter(other => other !== row)
      .map(other => {
        const deltaX = Math.fround(positions[2 * other] - positions[2 * row]);
        const deltaY = Math.fround(positions[2 * other + 1] - positions[2 * row + 1]);
        const squaredDistance = Math.fround(Math.fround(deltaX ** 2) + Math.fround(deltaY ** 2));
        return {other, squaredDistance};
      });
    // The existing point-pattern format admits only squared distances up to its f32 ceiling.
    const nearest = candidates
      .filter(candidate => candidate.squaredDistance <= Math.fround(3e38))
      .sort(
        (left, right) => left.squaredDistance - right.squaredDistance || left.other - right.other
      )[0];
    if (nearest) {
      neighborIds[row] = nearest.other;
      neighborDistances[row] = Math.fround(Math.sqrt(nearest.squaredDistance));
    }
  }
  return {includedRows, neighborIds, neighborDistances};
}
