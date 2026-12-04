// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Point} from './street-parcel-reference';

export type CutLine = readonly [Point, Point];
export type ParcelVertex = {point: Point; halfEdge: number};
export type ParcelBlock = readonly (readonly ParcelVertex[])[];

export const NEW_EDGE = 0xffffffff;
export const OBLIQUE_CUT: CutLine = [
  [1, -1],
  [4, 5]
];
export const CORNER_CUT: CutLine = [
  [0, 0],
  [6, 4]
];
export const TANGENT_CUT: CutLine = [
  [0, 0],
  [6, 0]
];

export function makeRing(points: readonly Point[], firstHalfEdge = 0): ParcelVertex[] {
  return points.map((point, index) => ({point, halfEdge: firstHalfEdge + 3 * index}));
}

export const MAIN_SHELL = makeRing(
  [
    [0, 0],
    [6, 0],
    [6, 4],
    [0, 4]
  ],
  7
);
export const DISJOINT_SHELL = makeRing(
  [
    [10, 0],
    [12, 0],
    [12, 1],
    [10, 1]
  ],
  24
);
export const SECOND_SHELL = makeRing(
  [
    [3, 6],
    [4, 6],
    [7, 6],
    [7, 8],
    [3, 8]
  ],
  51
);
export const SHELL_WITH_HOLE: ParcelBlock = [
  makeRing(
    [
      [7, 10],
      [10, 10],
      [10, 13],
      [7, 13]
    ],
    74
  ),
  makeRing(
    [
      [8, 11],
      [8, 12],
      [9, 12],
      [9, 11]
    ],
    101
  )
];
export const CONCAVE_SHELL = makeRing(
  [
    [-6, 0],
    [-3, 0],
    [-5, 1],
    [-3, 2],
    [-6, 2]
  ],
  120
);

function determinant(line: CutLine, point: Point): number {
  const [[firstX, firstY], [secondX, secondY]] = line;
  return (secondX - firstX) * (point[1] - firstY) - (secondY - firstY) * (point[0] - firstX);
}

/**
 * Independent float64 half-plane clip, run separately for each side via Sutherland–Hodgman.
 * Use hand-derived lattice expectations when subtracting a distant line origin can erase
 * differences between fixture vertices in float64. This oracle assumes those differences
 * are resolved in its line-relative coordinates.
 */
export function clipParcel(shell: readonly ParcelVertex[], line: CutLine): ParcelVertex[][] {
  const distances = shell.map(({point}) => determinant(line, point));
  if (!(distances.some(value => value > 0) && distances.some(value => value < 0))) return [];
  return [1, -1].map(side => {
    const kept: {point: Point; incoming: number}[] = [];
    for (const [index, vertex] of shell.entries()) {
      const previousIndex = (index + shell.length - 1) % shell.length;
      const previous = shell[previousIndex];
      const previousDistance = side * distances[previousIndex];
      const currentDistance = side * distances[index];
      const previousInside = previousDistance >= 0;
      const currentInside = currentDistance >= 0;
      if (previousInside !== currentInside && previousDistance !== 0 && currentDistance !== 0) {
        const weight = previousDistance / (previousDistance - currentDistance);
        kept.push({
          point: [
            (1 - weight) * previous.point[0] + weight * vertex.point[0],
            (1 - weight) * previous.point[1] + weight * vertex.point[1]
          ],
          incoming: previousInside ? previous.halfEdge : NEW_EDGE
        });
      }
      if (currentInside) {
        kept.push({
          point: vertex.point,
          incoming: previousInside || currentDistance !== 0 ? previous.halfEdge : NEW_EDGE
        });
      }
    }
    const vertices = kept.map(({point}, index) => ({
      point,
      halfEdge: kept[(index + 1) % kept.length].incoming
    }));
    const origin = vertices.findIndex(vertex => vertex.halfEdge === NEW_EDGE) + 1;
    return [...vertices.slice(origin), ...vertices.slice(0, origin)];
  });
}

export function ringArea(ring: readonly ParcelVertex[]): number {
  // Signed shoelace area, independent of the clipping decisions.
  return (
    ring.reduce((twiceArea, {point: [x, y]}, index) => {
      const [nextX, nextY] = ring[(index + 1) % ring.length].point;
      return twiceArea + x * nextY - y * nextX;
    }, 0) / 2
  );
}
