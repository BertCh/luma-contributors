// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Pinned independently from WGSL and the published TypeScript constant. */
export const DOCUMENTED_COVERAGE_FACTOR = 1.0703125;

type Point = readonly [number, number];
export type Rectangle = readonly [number, number, number, number];

function distance(first: Point, second: Point): number {
  return Math.hypot(first[0] - second[0], first[1] - second[1]);
}

function clipToNearestCell(polygon: Point[], site: Point, other: Point): Point[] {
  const normalX = other[0] - site[0];
  const normalY = other[1] - site[1];
  const middleX = (other[0] + site[0]) / 2;
  const middleY = (other[1] + site[1]) / 2;
  const side = (point: Point) => (point[0] - middleX) * normalX + (point[1] - middleY) * normalY;
  const clipped: Point[] = [];
  let previous = polygon[polygon.length - 1];
  let previousSide = side(previous);
  for (const point of polygon) {
    const currentSide = side(point);
    if (previousSide > 0 !== currentSide > 0) {
      const fraction = previousSide / (previousSide - currentSide);
      clipped.push([
        previous[0] + (point[0] - previous[0]) * fraction,
        previous[1] + (point[1] - previous[1]) * fraction
      ]);
    }
    if (currentSide <= 0) clipped.push(point);
    previous = point;
    previousSide = currentSide;
  }
  return clipped;
}

/** Independent small-fixture oracle using exhaustive pairs and clipped Voronoi cells. */
export function measurePoissonDiskSample(
  positions: readonly number[],
  domain: readonly Rectangle[]
) {
  const points: Point[] = [];
  let allInDomain = positions.length % 2 === 0;
  let minimumDistance = Infinity;
  for (let index = 0; index < positions.length; index += 2) {
    const point: Point = [positions[index], positions[index + 1]];
    allInDomain &&=
      point.every(Number.isFinite) &&
      domain.some(
        ([minX, minY, maxX, maxY]) =>
          point[0] >= minX && point[0] <= maxX && point[1] >= minY && point[1] <= maxY
      );
    for (const other of points) {
      minimumDistance = Math.min(
        minimumDistance,
        Math.hypot(point[0] - other[0], point[1] - other[1])
      );
    }
    points.push(point);
  }

  if (domain.length && (!points.length || !positions.every(Number.isFinite))) {
    return {allInDomain, minimumDistance, maximumDistance: Infinity};
  }
  let maximumDistance = 0;
  for (const [minX, minY, maxX, maxY] of domain) {
    const rectangle: Point[] = [
      [minX, minY],
      [maxX, minY],
      [maxX, maxY],
      [minX, maxY]
    ];
    for (const site of points) {
      let polygon = rectangle;
      for (const other of points) {
        if (!polygon.length) break;
        if (other !== site) polygon = clipToNearestCell(polygon, site, other);
      }
      // Distance to this site's point is convex on the clipped cell. A vertex attains its maximum.
      for (const vertex of polygon)
        maximumDistance = Math.max(maximumDistance, distance(site, vertex));
    }
  }
  return {allInDomain, minimumDistance, maximumDistance};
}

/** Counts unresolved cells by brute-force distances to the documented 8x8 rectangle probes. */
export function countUnresolvedRectangleCells(
  positions: readonly number[],
  bounds: Rectangle,
  gridSize: readonly [number, number],
  radius: number
): number {
  const [columns, rows] = gridSize;
  const [minX, minY, maxX, maxY] = bounds;
  const columnWidth = (maxX - minX) / columns;
  const rowHeight = (maxY - minY) / rows;
  const checkDistance = radius * Math.sqrt(1.0000152587890625);
  let unresolved = 0;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      let covered = true;
      for (let probe = 0; probe < 64 && covered; probe++) {
        const point: Point = [
          minX + columnWidth * (column + ((probe % 8) + 0.5) / 8),
          minY + rowHeight * (row + (Math.floor(probe / 8) + 0.5) / 8)
        ];
        covered = positions.some(
          (horizontal, index) =>
            index % 2 === 0 && distance(point, [horizontal, positions[index + 1]]) <= checkDistance
        );
      }
      if (!covered) unresolved++;
    }
  }
  return unresolved;
}

/** Magnitude of the fourth angular moment for one sample's near pairs. */
export function measureDirectionalPairMoment(positions: readonly number[], radius: number): number {
  let cosineMoment = 0;
  let sineMoment = 0;
  let pairs = 0;
  for (let index = 0; index < positions.length; index += 2) {
    for (let other = index + 2; other < positions.length; other += 2) {
      const deltaX = positions[index] - positions[other];
      const deltaY = positions[index + 1] - positions[other + 1];
      const pairDistance = Math.hypot(deltaX, deltaY);
      if (pairDistance < radius || pairDistance > radius * 1.3) continue;
      const angle = 4 * Math.atan2(deltaY, deltaX);
      cosineMoment += Math.cos(angle);
      sineMoment += Math.sin(angle);
      pairs++;
    }
  }
  return Math.hypot(cosineMoment, sineMoment) / pairs;
}

/** Square lattice with only its nearest neighbors in the unit-radius pair shell. */
export function getSquareLatticeControl(sideCount: number, angle: number): number[] {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  return Array.from({length: sideCount ** 2}, (_, cell) => {
    const horizontal = 1.1 * (cell % sideCount);
    const vertical = 1.1 * Math.floor(cell / sideCount);
    return [horizontal * cosine - vertical * sine, horizontal * sine + vertical * cosine];
  }).flat();
}

/** Independent serial uniform dart reference for the directional diagnostic. */
export function throwReferenceDarts(seed: number, size: number, radius: number): number[] {
  let state = seed;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const positions: number[] = [];
  for (let attempt = 0; attempt < 8000; attempt++) {
    const horizontal = size * random();
    const vertical = size * random();
    if (
      !positions.some(
        (x, index) =>
          index % 2 === 0 && Math.hypot(x - horizontal, positions[index + 1] - vertical) < radius
      )
    ) {
      positions.push(horizontal, vertical);
    }
  }
  return positions;
}

/** Converts each enabled pixel to an independent world rectangle, including descending axes. */
export function getEnabledRectangles(
  width: number,
  affine: readonly [number, number, number, number, number, number],
  mask: Uint32Array,
  validity?: Uint32Array,
  noDataValue = 0
): Rectangle[] {
  const [columnStep, , originX, , rowStep, originY] = affine;
  return Array.from(mask).flatMap((value, index) => {
    if (value === 0 || value === noDataValue || (validity && validity[index] === 0)) return [];
    const column = index % width;
    const row = Math.floor(index / width);
    const firstX = originX + columnStep * column;
    const firstY = originY + rowStep * row;
    const lastX = originX + columnStep * (column + 1);
    const lastY = originY + rowStep * (row + 1);
    return [
      [
        Math.min(firstX, lastX),
        Math.min(firstY, lastY),
        Math.max(firstX, lastX),
        Math.max(firstY, lastY)
      ]
    ];
  });
}
