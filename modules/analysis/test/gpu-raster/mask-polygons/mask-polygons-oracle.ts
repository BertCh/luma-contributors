// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

type Position = readonly [number, number];

export type MaskPolygonScene = {
  grid: GPURasterMetadata;
  values: readonly number[];
  connectivity?: 4 | 8;
  validity?: readonly number[];
  noDataValue?: number;
  localOrigin?: Position;
};

type Edge = {first: Position; last: Position; owner: number; side: number};
type Ring = {positions: Position[]; signedLatticeArea: number; startEdge: number};
type Polygon = {
  classValue: number;
  sourceRow: number;
  cellCount: number;
  area: number;
  rings: Ring[];
};

const CORNERS: readonly Position[] = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1]
];

export function getRingSignedArea(positions: readonly Position[]): number {
  return (
    positions
      .slice(1)
      .reduce(
        (sum, last, index) => sum + positions[index][0] * last[1] - positions[index][1] * last[0],
        0
      ) / 2
  );
}

/** Flood-fill class components, cancel internal unit edges and walk their remaining boundaries. */
export function polygonizeMaskOnCPU(scene: MaskPolygonScene): Polygon[] {
  const {grid, values, validity, noDataValue, connectivity = 4} = scene;
  const {width, height, affine} = grid;
  const [columnX, rowX, translateX, columnY, rowY, translateY] = affine;
  const [originX, originY] = scene.localOrigin ?? [0, 0];
  const signedCellArea = columnX * rowY - rowX * columnY;
  const shift = grid.pixelInterpretation === 'area' ? 0 : -0.5;
  const classAt = (column: number, row: number): number | undefined => {
    if (column < 0 || column >= width || row < 0 || row >= height) return undefined;
    const index = row * width + column;
    const value = values[index];
    return validity?.[index] === 0 || value === 0xffffffff || value === noDataValue
      ? undefined
      : value;
  };
  const visited = new Set<number>();
  const polygons: Polygon[] = [];
  const pointKey = (point: Position) => point.join(',');
  const edgeKey = (first: Position, last: Position) => `${pointKey(first)}:${pointKey(last)}`;
  for (let seed = 0; seed < width * height; seed++) {
    const classValue = classAt(seed % width, Math.floor(seed / width));
    if (classValue === undefined || visited.has(seed)) continue;
    const pending = [seed];
    visited.add(seed);
    const edges = new Map<string, Edge>();
    let cellCount = 0;
    while (pending.length > 0) {
      const owner = pending.pop()!;
      const column = owner % width;
      const row = Math.floor(owner / width);
      cellCount++;
      const corners = CORNERS.map(
        ([offsetX, offsetY]): Position => [column + offsetX, row + offsetY]
      );
      for (const [side, first] of corners.entries()) {
        const last = corners[(side + 1) % 4];
        if (!edges.delete(edgeKey(last, first)))
          edges.set(edgeKey(first, last), {first, last, owner, side});
      }
      for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
        for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
          if (connectivity === 4 && rowOffset !== 0 && columnOffset !== 0) continue;
          const neighbor = (row + rowOffset) * width + column + columnOffset;
          if (
            classAt(column + columnOffset, row + rowOffset) === classValue &&
            !visited.has(neighbor)
          ) {
            visited.add(neighbor);
            pending.push(neighbor);
          }
        }
      }
    }

    const outgoing = new Map<string, Edge[]>();
    for (const edge of edges.values()) {
      const key = pointKey(edge.first);
      const choices = outgoing.get(key) ?? [];
      choices.push(edge);
      outgoing.set(key, choices);
    }
    const rings: Ring[] = [];
    const untraced = new Set(edges.values());
    while (untraced.size > 0) {
      const first = untraced.values().next().value!;
      const lattice: Position[] = [first.first];
      const kept: {position: Position; edge: number}[] = [];
      let edge = first;
      do {
        if (!untraced.delete(edge)) throw new Error('Boundary edge lies on multiple cycles');
        lattice.push(edge.last);
        const choices = outgoing.get(pointKey(edge.last))!;
        // All edges in this map already belong to the same flood-filled component. If two
        // choices meet at a vertex, switching cells follows the same complementary boundary.
        const next =
          choices.length === 1 ? choices[0] : choices.find(choice => choice.owner !== edge.owner)!;
        const acrossClass = ({owner, side}: Edge) =>
          classAt(
            (owner % width) + Number(side === 1) - Number(side === 3),
            Math.floor(owner / width) + Number(side === 2) - Number(side === 0)
          );
        if (edge.side !== next.side || acrossClass(edge) !== acrossClass(next)) {
          const column = edge.last[0] + shift;
          const row = edge.last[1] + shift;
          kept.push({
            position: [
              translateX - originX + column * columnX + row * rowX,
              translateY - originY + row * rowY + column * columnY
            ],
            edge: 4 * edge.owner + edge.side
          });
        }
        edge = next;
      } while (edge !== first);

      const signedLatticeArea = getRingSignedArea(lattice);
      if (signedCellArea < 0) kept.reverse();
      const canonical = kept.reduce((best, current, index) => {
        const [x, y] = current.position;
        const [bestX, bestY] = kept[best].position;
        return x < bestX ||
          (x === bestX && (y < bestY || (y === bestY && current.edge < kept[best].edge)))
          ? index
          : best;
      }, 0);
      const positions = [...kept.slice(canonical), ...kept.slice(0, canonical)].map(
        row => row.position
      );
      positions.push(positions[0]);
      rings.push({positions, signedLatticeArea, startEdge: kept[canonical].edge});
    }
    rings.sort(
      (left, right) =>
        Number(left.signedLatticeArea < 0) - Number(right.signedLatticeArea < 0) ||
        left.startEdge - right.startEdge
    );
    polygons.push({
      classValue,
      sourceRow: seed,
      cellCount,
      area: cellCount * Math.abs(signedCellArea),
      rings
    });
  }
  return polygons;
}

export function createMaskPolygonScene(
  rows: readonly (readonly number[])[],
  affine: GPURasterMetadata['affine'] = [1, 0, 0, 0, 1, 0]
): MaskPolygonScene {
  return {
    grid: {width: rows[0].length, height: rows.length, affine, pixelInterpretation: 'area'},
    values: rows.flat()
  };
}

/** Two holes along a single class run, plus a second polygon of class 1 nested inside the first. */
export const NESTED_MASK_SCENE = createMaskPolygonScene([
  [1, 1, 1, 1, 1, 1, 1],
  [1, 2, 2, 2, 1, 3, 1],
  [1, 2, 1, 2, 1, 3, 1],
  [1, 2, 2, 2, 1, 3, 1],
  [1, 1, 1, 1, 1, 1, 1]
]);

/** Both orientations of two single-cell holes touching at one vertex (GDAL cases 5 and 6). */
export const TOUCHING_HOLE_SCENES = [
  createMaskPolygonScene([
    [1, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 1, 1]
  ]),
  createMaskPolygonScene([
    [1, 1, 1, 1],
    [1, 1, 0, 1],
    [1, 0, 1, 1],
    [1, 1, 1, 1]
  ])
] as const;
