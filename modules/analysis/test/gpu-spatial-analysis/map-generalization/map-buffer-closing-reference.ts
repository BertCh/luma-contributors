// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isInsidePolygons} from '../polygon-buffer/polygon-buffer-test-utils';

type Ring = number[];
type Polygon = Ring[];

export type ClosingFixture = {
  name: string;
  features: Polygon[][];
  /** Each interior witness identifies one expected output and its complete source membership. */
  components: {point: [number, number]; sources: number[]}[];
  /** Points a wrong topology or an uncontracted expansion would include. */
  outside: [number, number][];
  area: [number, number];
  /** Expected number of rings per component when testing hole collapse. */
  ringCounts?: number[];
};

function rectangle(left: number, bottom: number, right: number, top: number): Ring {
  return [left, bottom, right, bottom, right, top, left, top];
}

export const TRIANGULAR_HOLE_RINGS = [rectangle(-4, -4, 7, 7), [0, 0, 3, 0, 0, 3]];
export const ROTATED_SQUARE_RING = [0, 2, 2, 0, 0, -2, -2, 0];
export const ROTATED_SQUARE_HOLE_RINGS = [rectangle(-5, -5, 5, 5), ROTATED_SQUARE_RING];

export const MAP_BUFFER_CLOSING_FIXTURES: ClosingFixture[] = [
  {
    name: 'separated rectangles',
    features: [[[rectangle(0, 0, 4, 4)]], [[rectangle(8, 0, 12, 4)]]],
    components: [
      {point: [2, 2], sources: [0]},
      {point: [10, 2], sources: [1]}
    ],
    outside: [
      [6, 2],
      [-0.5, 2]
    ],
    area: [32, 32]
  },
  {
    name: 'rectangles sharing an edge',
    features: [[[rectangle(0, 0, 4, 4)]], [[rectangle(4, 0, 8, 4)]]],
    components: [{point: [4, 2], sources: [0, 1]}],
    outside: [
      [-0.5, 2],
      [8.5, 2]
    ],
    area: [32, 32]
  },
  {
    name: 'one source feature with two polygon parts',
    features: [[[rectangle(0, 0, 4, 4)], [rectangle(8, 0, 12, 4)]]],
    components: [
      {point: [2, 2], sources: [0]},
      {point: [10, 2], sources: [0]}
    ],
    outside: [[6, 2]],
    area: [32, 32]
  },
  {
    name: 'bridge across a narrow gap',
    features: [[[rectangle(0, 0, 4, 6)]], [[rectangle(5, 0, 9, 6)]]],
    components: [{point: [4.5, 3], sources: [0, 1]}],
    outside: [
      [4.5, 0.035],
      [-0.5, 3]
    ],
    area: [52, 54]
  },
  {
    name: 'expanded union that splits during contraction',
    features: [[[rectangle(0, 0, 1, 1)]], [[rectangle(2.875, 0, 3.875, 1)]]],
    components: [
      {point: [0.5, 0.5], sources: [0]},
      {point: [3.375, 0.5], sources: [1]}
    ],
    // The union at this x is only 1 + 2 sqrt(1 - (15/16)^2) high, less than the erosion diameter.
    outside: [[1.9375, 0.5]],
    area: [2, 2.75]
  },
  {
    name: 'concave L',
    features: [[[[0, 0, 8, 0, 8, 2, 2, 2, 2, 8, 0, 8]]]],
    components: [{point: [2.125, 2.125], sources: [0]}],
    outside: [
      [2.35, 2.35],
      [4, 4],
      [-0.5, 4]
    ],
    // The only addition is a unit square minus the quadrant centered in the notch at (3, 3).
    area: [28.15, 28.3]
  },
  {
    name: 'large and small holes with a contained source and a separate island',
    features: [
      [[rectangle(0, 0, 16, 12), rectangle(3, 3, 9, 9), rectangle(12, 4, 13, 5)]],
      [[rectangle(0.5, 0.5, 1.5, 1.5)]],
      [[rectangle(5.5, 5.5, 6.5, 6.5)]]
    ],
    components: [
      {point: [12.5, 4.5], sources: [0, 1]},
      {point: [6, 6], sources: [2]}
    ],
    outside: [
      [4.5, 6],
      [-0.5, 6]
    ],
    // 192 shell + 1 island - (36 - 4 + pi) remaining rounded hole.
    area: [157.75, 158.1],
    ringCounts: [1, 2]
  },
  {
    name: 'triangle hole with inradius below the closing radius',
    features: [[TRIANGULAR_HOLE_RINGS]],
    // The incenter of this right isosceles triangle is (inradius, inradius).
    components: [{point: [3 / (2 + Math.SQRT2), 3 / (2 + Math.SQRT2)], sources: [0]}],
    outside: [[-4.5, 0]],
    area: [121, 121],
    ringCounts: [1]
  }
];

// The tiny footprints surround the origin but are separated from the central closed component.
// Every point within radius 1.02 of the origin is within 1.02 of one of the centers,
// even at the 60-degree midpoints. Each square contains a disk of radius 0.02.
export const DETACHED_CLOSING_FEATURES: ClosingFixture['features'] = [0, 1, 2].map(index => {
  const angle = (index * 2 * Math.PI) / 3;
  const x = Math.cos(angle);
  const y = Math.sin(angle);
  return [[rectangle(x - 0.02, y - 0.02, x + 0.02, y + 0.02)]];
});

function distanceToRingSquared(x: number, y: number, ring: Ring): number {
  let minimum = Infinity;
  for (
    let index = 0, previous = ring.length - 2;
    index < ring.length;
    previous = index, index += 2
  ) {
    const startX = ring[previous];
    const startY = ring[previous + 1];
    const deltaX = ring[index] - startX;
    const deltaY = ring[index + 1] - startY;
    const lengthSquared = deltaX ** 2 + deltaY ** 2;
    const fraction = lengthSquared
      ? Math.max(0, Math.min(1, ((x - startX) * deltaX + (y - startY) * deltaY) / lengthSquared))
      : 0;
    minimum = Math.min(
      minimum,
      (x - startX - fraction * deltaX) ** 2 + (y - startY - fraction * deltaY) ** 2
    );
  }
  return minimum;
}

/**
 * Independent test oracle. Sample the continuous Euclidean dilation (inside or within radius
 * of a boundary) on a 1/32-unit lattice, then erode with a disk on that lattice. No offset
 * curves, polygon Boolean operations, snap rounding or GPU stage results enter the calculation.
 */
export function referencePlanarClosing(features: Polygon[][], radius: number) {
  const polygons = features.flat();
  const rings = polygons.flat();
  const coordinates = rings.flat();
  const horizontal = coordinates.filter((_, index) => index % 2 === 0);
  const vertical = coordinates.filter((_, index) => index % 2 === 1);
  const subdivisions = 32;
  const margin = Math.ceil(2 * radius) + 1;
  const left = Math.floor(Math.min(...horizontal)) - margin;
  const bottom = Math.floor(Math.min(...vertical)) - margin;
  const width = (Math.ceil(Math.max(...horizontal)) + margin - left) * subdivisions;
  const height = (Math.ceil(Math.max(...vertical)) + margin - bottom) * subdivisions;
  const radiusSquared = radius ** 2;
  const dilation = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    const y = bottom + (row + 0.5) / subdivisions;
    for (let column = 0; column < width; column++) {
      const x = left + (column + 0.5) / subdivisions;
      dilation[row * width + column] = Number(
        isInsidePolygons(x, y, polygons) ||
          rings.some(ring => distanceToRingSquared(x, y, ring) <= radiusSquared)
      );
    }
  }
  const horizontalDistance = new Float64Array(width * height);
  // Distance along each row to its nearest sample outside the dilation.
  for (let row = 0; row < height; row++) {
    const start = row * width;
    let distance = Infinity;
    for (let column = 0; column < width; column++) {
      const index = start + column;
      distance = dilation[index] ? distance + 1 : 0;
      horizontalDistance[index] = distance;
    }
    distance = Infinity;
    for (let column = width - 1; column >= 0; column--) {
      const index = start + column;
      distance = dilation[index] ? distance + 1 : 0;
      horizontalDistance[index] = Math.min(horizontalDistance[index], distance);
    }
  }
  const closed = new Uint8Array(dilation.length);
  const reach = Math.floor(radius * subdivisions);
  const scaledRadiusSquared = radiusSquared * subdivisions ** 2;
  let areaCells = 0;
  for (let row = reach; row < height - reach; row++) {
    for (let column = reach; column < width - reach; column++) {
      const index = row * width + column;
      if (!dilation[index]) continue;
      let survives = true;
      // A vertical displacement plus the nearest horizontal exterior sample is sufficient
      // to tell whether this row intersects the erosion disk.
      for (let shift = -reach; shift <= reach; shift++) {
        if (horizontalDistance[index + shift * width] ** 2 + shift ** 2 <= scaledRadiusSquared) {
          survives = false;
          break;
        }
      }
      closed[index] = Number(survives);
      areaCells += closed[index];
    }
  }
  return {
    area: areaCells / subdivisions ** 2,
    contains(x: number, y: number): boolean {
      const row = Math.floor((y - bottom) * subdivisions);
      const column = Math.floor((x - left) * subdivisions);
      return (
        row >= 0 &&
        row < height &&
        column >= 0 &&
        column < width &&
        closed[row * width + column] !== 0
      );
    }
  };
}
