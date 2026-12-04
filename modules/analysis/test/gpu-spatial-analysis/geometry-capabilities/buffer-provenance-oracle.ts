// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Rectangle} from './geometry-capabilities-oracle';

export const BUFFER_SOURCES: readonly Rectangle[] = [
  [0, 0, 4, 4],
  [5, 0, 7, 2],
  [13, 0, 17, 4],
  [1, 1, 2, 2]
];
export const BUFFER_DISTANCES = [1, 2, -1, 0];
export const BUFFER_IDENTITIES = [801, 45, 801, 7];

type Position = readonly [number, number];

export function triangleInradiusOnCPU(first: Position, second: Position, third: Position): number {
  const distance = (start: Position, end: Position) =>
    Math.hypot(end[0] - start[0], end[1] - start[1]);
  const lengths = [distance(first, second), distance(second, third), distance(third, first)];
  const semiperimeter = lengths.reduce((total, length) => total + length, 0) / 2;
  const area = Math.sqrt(
    lengths.reduce((product, length) => product * (semiperimeter - length), semiperimeter)
  );
  return area / semiperimeter;
}

/** Source rows whose independently buffered rectangle has this point on a side. */
export function rectangleBoundaryOwnersOnCPU(
  sources: readonly Rectangle[],
  distances: readonly number[],
  [horizontal, vertical]: Position
): number[] {
  return sources.flatMap((source, row) => {
    const buffered = bufferRectangleOnCPU(source, distances[row]);
    if (!buffered) return [];
    const [west, south, east, north] = buffered;
    const onVertical =
      (horizontal === west || horizontal === east) && south <= vertical && vertical <= north;
    const onHorizontal =
      (vertical === south || vertical === north) && west <= horizontal && horizontal <= east;
    return onVertical || onHorizontal ? [row] : [];
  });
}

export type BufferComponent = {
  bounds: Rectangle;
  area: number;
  sources: number[];
  cells: Rectangle[];
};

/** Intersect offset half-planes of an axis-aligned rectangle with unbounded right-angle mitres. */
export function bufferRectangleOnCPU(bounds: Rectangle, distance: number): Rectangle | undefined {
  const [west, south, east, north] = bounds;
  const left = west - distance;
  const bottom = south - distance;
  const right = east + distance;
  const top = north + distance;
  return left < right && bottom < top ? [left, bottom, right, top] : undefined;
}

function intersectionArea(first: Rectangle, second: Rectangle) {
  return (
    Math.max(0, Math.min(first[2], second[2]) - Math.max(first[0], second[0])) *
    Math.max(0, Math.min(first[3], second[3]) - Math.max(first[1], second[1]))
  );
}

function describe(cells: Rectangle[], sources: readonly Rectangle[]): BufferComponent {
  return {
    bounds: [
      Math.min(...cells.map(bounds => bounds[0])),
      Math.min(...cells.map(bounds => bounds[1])),
      Math.max(...cells.map(bounds => bounds[2])),
      Math.max(...cells.map(bounds => bounds[3]))
    ],
    area: cells.reduce((sum, cell) => sum + intersectionArea(cell, cell), 0),
    sources: sources.flatMap((source, row) =>
      cells.some(cell => intersectionArea(cell, source) > 0) ? [row] : []
    ),
    cells
  };
}

/** Independent rectangular union by coordinate compression and four-neighbour components. */
export function bufferRectanglesOnCPU(
  sources: readonly Rectangle[],
  distances: readonly number[],
  dissolve: boolean
): BufferComponent[] {
  const rectangles = sources.flatMap((bounds, row) => {
    const rectangle = bufferRectangleOnCPU(bounds, distances[row]);
    return rectangle ? [rectangle] : [];
  });
  if (!dissolve) return rectangles.map(rectangle => describe([rectangle], sources));
  const ordered = (values: number[]) =>
    [...new Set(values)].sort((first, second) => first - second);
  const horizontal = ordered(rectangles.flatMap(bounds => [bounds[0], bounds[2]]));
  const vertical = ordered(rectangles.flatMap(bounds => [bounds[1], bounds[3]]));
  const cells = new Map<string, Rectangle>();
  const key = (column: number, row: number) => `${column},${row}`;
  for (let row = 1; row < vertical.length; row++) {
    for (let column = 1; column < horizontal.length; column++) {
      const cell: Rectangle = [
        horizontal[column - 1],
        vertical[row - 1],
        horizontal[column],
        vertical[row]
      ];
      if (rectangles.some(rectangle => intersectionArea(rectangle, cell) > 0)) {
        cells.set(key(column, row), cell);
      }
    }
  }
  const components: BufferComponent[] = [];
  while (cells.size > 0) {
    const first = cells.keys().next().value!;
    const queue = [first.split(',').map(Number)];
    const component: Rectangle[] = [];
    for (const [column, row] of queue) {
      const coordinate = key(column, row);
      const cell = cells.get(coordinate);
      if (!cell) continue;
      cells.delete(coordinate);
      component.push(cell);
      queue.push([column - 1, row], [column + 1, row], [column, row - 1], [column, row + 1]);
    }
    components.push(describe(component, sources));
  }
  return components;
}
