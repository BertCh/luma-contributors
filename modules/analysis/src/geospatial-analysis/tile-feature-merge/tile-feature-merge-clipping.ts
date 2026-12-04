// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type TilePosition = readonly [number, number];

/**
 * Restrict a closed boundary walk to the four half-planes of a rectangle. Return an open array
 * with implicit closure. A concave ring can split into several components. The inserted clip-line
 * connectors then retrace in opposite directions, which cancel in the overlay's even-odd fill.
 */
export function clipTileRing(
  ring: TilePosition[],
  bounds: readonly [number, number, number, number]
): TilePosition[] {
  for (const side of [0, 1, 2, 3] as const) {
    if (ring.length < 3) return [];
    const axis = side === 0 || side === 2 ? 0 : 1;
    const limit = bounds[side];
    const clipped: TilePosition[] = [];
    const isInside = (position: TilePosition) =>
      side < 2 ? position[axis] >= limit : position[axis] <= limit;
    let previous = ring[ring.length - 1];
    let previousInside = isInside(previous);
    for (const current of ring) {
      const currentInside = isInside(current);
      if (previousInside !== currentInside) {
        // Always interpolate from the lower coordinate so a reversed source edge yields the same
        // point. Set the normal coordinate to the declared bound exactly.
        const [lower, upper] =
          previous[axis] < current[axis] ? [previous, current] : [current, previous];
        const otherAxis = axis === 0 ? 1 : 0;
        const fraction = (limit - lower[axis]) / (upper[axis] - lower[axis]);
        const from = lower[otherAxis];
        const to = upper[otherAxis];
        const ordinate = Math.min(
          Math.max(from, to),
          Math.max(Math.min(from, to), fraction === 1 ? to : from + fraction * (to - from))
        );
        appendDistinct(clipped, axis === 0 ? [limit, ordinate] : [ordinate, limit]);
      }
      if (currentInside) appendDistinct(clipped, current);
      previous = current;
      previousInside = currentInside;
    }
    if (clipped.length > 1 && sameTilePosition(clipped[0], clipped[clipped.length - 1])) {
      clipped.pop();
    }
    ring = clipped;
  }

  // Translate the fan to its first vertex before summing. For a valid simple input ring all
  // clipped components have the same winding, so a zero sum has no retained area.
  if (ring.length < 3) return [];
  const [originX, originY] = ring[0];
  let doubledArea = 0;
  for (let vertex = 1; vertex + 1 < ring.length; vertex++) {
    const [x, y] = ring[vertex];
    const [nextX, nextY] = ring[vertex + 1];
    doubledArea += (x - originX) * (nextY - originY) - (y - originY) * (nextX - originX);
  }
  return doubledArea === 0 ? [] : ring;
}

export function sameTilePosition(first: TilePosition, second: TilePosition): boolean {
  return first[0] === second[0] && first[1] === second[1];
}

function appendDistinct(positions: TilePosition[], position: TilePosition): void {
  if (!positions.length || !sameTilePosition(positions[positions.length - 1], position)) {
    positions.push(position);
  }
}
