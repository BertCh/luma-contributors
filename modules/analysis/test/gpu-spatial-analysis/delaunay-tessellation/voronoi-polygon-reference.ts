// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type VoronoiPoint = readonly [number, number];
export type VoronoiBounds = readonly [number, number, number, number];

/** Signed triangle fan in a frame translated to the first vertex. */
export function getVoronoiReferenceArea(ring: readonly VoronoiPoint[]): number {
  if (ring.length < 3) return 0;
  const [originHorizontal, originVertical] = ring[0];
  let twiceArea = 0;
  for (let index = 2; index < ring.length; index++) {
    const first = ring[index - 1];
    const second = ring[index];
    twiceArea +=
      (first[0] - originHorizontal) * (second[1] - originVertical) -
      (first[1] - originVertical) * (second[0] - originHorizontal);
  }
  return twiceArea / 2;
}

export function containsVoronoiReferencePoint(
  ring: readonly VoronoiPoint[],
  point: VoronoiPoint,
  tolerance = 0
): boolean {
  if (ring.length < 3) return false;
  return ring.every((first, index) => {
    const second = ring[(index + 1) % ring.length];
    if (first[0] === second[0] && first[1] === second[1]) return true;
    return (
      (second[0] - first[0]) * (point[1] - first[1]) -
        (second[1] - first[1]) * (point[0] - first[0]) >=
      -tolerance
    );
  });
}

/** Exhaustive float64 clipping against lines through the pairwise midpoints. */
export function clipVoronoiReference(
  sites: readonly VoronoiPoint[],
  bounds: VoronoiBounds
): Map<number, VoronoiPoint[]> {
  const [minimumX, minimumY, maximumX, maximumY] = bounds;
  const unique = sites
    .map((point, row) => ({
      point,
      row,
      owner: sites.findIndex(other => point[0] === other[0] && point[1] === other[1])
    }))
    .filter(site => site.row === site.owner);
  const cells = new Map<number, VoronoiPoint[]>();
  for (const site of unique) {
    let ring: VoronoiPoint[] = [
      [minimumX, minimumY],
      [maximumX, minimumY],
      [maximumX, maximumY],
      [minimumX, maximumY]
    ];
    for (const other of unique) {
      if (site.row === other.row || !ring.length) continue;
      const horizontalMidpoint = (site.point[0] + other.point[0]) / 2;
      const verticalMidpoint = (site.point[1] + other.point[1]) / 2;
      const horizontalNormal = other.point[0] - site.point[0];
      const verticalNormal = other.point[1] - site.point[1];
      // The signed affine form cancels the common quadratic terms before evaluating.
      const bisectorSide = ([horizontal, vertical]: VoronoiPoint) =>
        (horizontal - horizontalMidpoint) * horizontalNormal +
        (vertical - verticalMidpoint) * verticalNormal;
      const clipped: VoronoiPoint[] = [];
      for (let index = 0; index < ring.length; index++) {
        const first = ring[index];
        const second = ring[(index + 1) % ring.length];
        const firstDifference = bisectorSide(first);
        const secondDifference = bisectorSide(second);
        if (firstDifference <= 0) clipped.push(first);
        if (firstDifference * secondDifference < 0) {
          const fraction = firstDifference / (firstDifference - secondDifference);
          clipped.push([
            first[0] + fraction * (second[0] - first[0]),
            first[1] + fraction * (second[1] - first[1])
          ]);
        }
      }
      ring = clipped;
    }
    if (getVoronoiReferenceArea(ring) > 0) cells.set(site.row, ring);
  }
  return cells;
}
