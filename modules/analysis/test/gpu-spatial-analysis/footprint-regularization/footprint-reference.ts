// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number];
export type Footprint = readonly (readonly Point[])[];

export const SETTINGS = {angleTolerance: 0.18, maximumDisplacement: 0.35, areaTolerance: 0.001};

export const RECTANGLE: readonly Point[] = [
  [0, 0],
  [8, 0],
  [8, 6],
  [0, 6]
];
export const NOISY_SHELL: readonly Point[] = [
  [-0.2, 0],
  [8.2, 0],
  [7.8, 6],
  [0.2, 6]
];
export const HOLE: readonly Point[] = [
  [2, 2],
  [2, 4],
  [6, 4],
  [6, 2]
];
export const NOISY_HOLE: readonly Point[] = [
  [2.08, 2],
  [1.92, 4],
  [6.08, 4],
  [5.92, 2]
];
export const NONORTHOGONAL: Footprint = [
  [
    [0, 0],
    [7, 0],
    [5, 4],
    [0, 4]
  ]
];
export const OUTSIDE_AFTER_SNAP: Footprint = [
  NOISY_SHELL,
  [
    [-0.1, 0.5],
    [-0.1, 1],
    [-0.03, 1],
    [-0.03, 0.5]
  ]
];
// The two nearly vertical right sides both fit x = 5.0625. The short horizontal
// edge at y = 3 would then have two identical endpoints.
export const COLLAPSED_HOLE: Footprint = [
  RECTANGLE,
  [
    [2, 1],
    [2, 5],
    [4.9375, 5],
    [5.1875, 3],
    [5.125, 3],
    [5, 1]
  ]
];
export const CROSSED: Footprint = [
  [
    [0, 0],
    [8, 6],
    [8, 0],
    [0, 6]
  ]
];
// These holes cross at y = 3.5. Their fitted boundaries at x = 4 and x = 4.25
// separate, so a check of the proposed geometry alone would accept the result.
export const CROSSING_HOLES: Footprint = [
  RECTANGLE,
  [
    [1, 1],
    [1, 4],
    [4.1875, 4],
    [3.8125, 1]
  ],
  [
    [4.4375, 1],
    [4.0625, 4],
    [7, 4],
    [7, 1]
  ]
];
export const TIGHT_AREA: Footprint = [
  [
    [-0.25, 0],
    [8.25, 0],
    [7.75, 6],
    [0.25, 6]
  ]
];
const EXACT_RIGHT_EDGE = 1 + 2 ** -23;
export const ALREADY_ORTHOGONAL: Footprint = [
  [
    [-8, 1],
    [EXACT_RIGHT_EDGE, 1],
    [EXACT_RIGHT_EDGE, 5],
    [-8, 5]
  ]
];
// Unequal opposite slopes make the midpoint fit change area before rescaling.
export const UNEQUAL_SIDES: Footprint = [
  [
    [0.1, 0.05],
    [8.2, -0.1],
    [7.9, 6.2],
    [0.1, 5.85]
  ]
];

export function tiltedTrapezoid(angle: number): Footprint {
  // Symmetry puts the binary64 fitted axes on world X/Y. Both sides have the requested
  // angular deviation from vertical before rounding to float32.
  const halfShift = 3 * Math.tan(angle);
  const bottom = Math.fround(4 + halfShift);
  const top = Math.fround(4 - halfShift);
  return [
    [
      [-bottom, 0],
      [bottom, 0],
      [top, 6],
      [-top, 6]
    ]
  ];
}

export function subdivideBottom(ring: readonly Point[], insertedCount: number): Footprint {
  const insideWall = Array.from({length: insertedCount}, (_, index): Point => [(index + 1) / 8, 0]);
  return [[ring[0], ...insideWall, ...ring.slice(1)]];
}

/** Compare the coordinates at the precision of the stored output. */
export function footprintChanged(original: Footprint, proposed: Footprint): boolean {
  return original.some((ring, ringIndex) =>
    ring.some(
      (point, index) =>
        Math.fround(point[0]) !== Math.fround(proposed[ringIndex][index][0]) ||
        Math.fround(point[1]) !== Math.fround(proposed[ringIndex][index][1])
    )
  );
}

export function rotate(point: Point): Point {
  const angle = 0.37;
  const [horizontal, vertical] = point;
  return [
    20 + horizontal * Math.cos(angle) - vertical * Math.sin(angle),
    -12 + horizontal * Math.sin(angle) + vertical * Math.cos(angle)
  ];
}

export function signedArea(ring: readonly Point[]): number {
  return (
    ring.reduce((sum, point, index) => {
      const next = ring[(index + 1) % ring.length];
      return sum + point[0] * next[1] - point[1] * next[0];
    }, 0) / 2
  );
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1]];
}

function cross(first: Point, second: Point): number {
  return first[0] * second[1] - first[1] * second[0];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1];
}

function edges(ring: readonly Point[]): [Point, Point][] {
  return ring.map((point, index) => [point, ring[(index + 1) % ring.length]]);
}

export function maximumBearingChange(
  original: readonly Point[],
  proposed: readonly Point[]
): number {
  return Math.max(
    ...edges(proposed).map(([start, end], index) => {
      const difference = subtract(end, start);
      const source = subtract(original[(index + 1) % original.length], original[index]);
      return Math.atan2(Math.abs(cross(source, difference)), dot(source, difference));
    })
  );
}

function preservesRelativeArea(original: number, proposed: number, tolerance: number): boolean {
  return original * proposed > 0 && Math.abs(proposed - original) <= Math.abs(original) * tolerance;
}

function touches(first: [Point, Point], second: [Point, Point]): boolean {
  const [start, end] = first;
  const [otherStart, otherEnd] = second;
  for (const axis of [0, 1] as const) {
    if (
      Math.min(start[axis], end[axis]) > Math.max(otherStart[axis], otherEnd[axis]) ||
      Math.min(otherStart[axis], otherEnd[axis]) > Math.max(start[axis], end[axis])
    ) {
      return false;
    }
  }
  const side = (segment: [Point, Point], point: Point) =>
    cross(subtract(segment[1], segment[0]), subtract(point, segment[0]));
  return (
    side(first, otherStart) * side(first, otherEnd) <= 0 &&
    side(second, start) * side(second, end) <= 0
  );
}

function inside(ring: readonly Point[], point: Point): boolean {
  let crossings = 0;
  for (const [start, end] of edges(ring)) {
    if (start[1] > point[1] !== end[1] > point[1]) {
      const crossing =
        start[0] + ((point[1] - start[1]) * (end[0] - start[0])) / (end[1] - start[1]);
      crossings += Number(crossing > point[0]);
    }
  }
  return crossings % 2 === 1;
}

function topologyIsSimple(footprint: Footprint): boolean {
  return footprint.every((ring, row) => {
    const segments = edges(ring);
    if (segments.some(([start, end]) => start[0] === end[0] && start[1] === end[1])) {
      return false;
    }
    if (
      segments.some((segment, index) =>
        segments.some(
          (other, otherIndex) =>
            otherIndex > index + 1 &&
            !(index === 0 && otherIndex === segments.length - 1) &&
            touches(segment, other)
        )
      )
    ) {
      return false;
    }
    if (row > 0 && !inside(footprint[0], ring[0])) {
      return false;
    }
    return footprint
      .slice(row + 1)
      .every(
        other =>
          !segments.some(segment => edges(other).some(edge => touches(segment, edge))) &&
          (row === 0 || (!inside(ring, other[0]) && !inside(other, ring[0])))
      );
  });
}

/**
 * Binary64 construction for four-sided fixture rings. Fits lines in world coordinates and
 * intersects pairs of normal equations. The GPU fits cyclic runs in a translated basis.
 */
export function squareQuadrilateralsOnCPU(footprint: Footprint, settings = SETTINGS): Footprint {
  if (
    settings.angleTolerance <= 0 ||
    settings.maximumDisplacement <= 0 ||
    settings.areaTolerance <= 0 ||
    footprint.some(ring => ring.length !== 4) ||
    !topologyIsSimple(footprint)
  ) {
    return footprint;
  }
  let real = 0;
  let imaginary = 0;
  for (const [start, end] of edges(footprint[0])) {
    const [horizontal, vertical] = subtract(end, start);
    const bearing = Math.atan2(vertical, horizontal);
    const length = Math.hypot(horizontal, vertical);
    real += length * Math.cos(4 * bearing);
    imaginary += length * Math.sin(4 * bearing);
  }
  const bearing = Math.atan2(imaginary, real) / 4;
  const horizontal: Point = [Math.cos(bearing), Math.sin(bearing)];
  const vertical: Point = [-horizontal[1], horizontal[0]];
  const candidate: Point[][] = [];
  for (const ring of footprint) {
    const lines = edges(ring).map(([start, end]) => {
      const difference = subtract(end, start);
      const normal =
        Math.abs(dot(difference, horizontal)) > Math.abs(dot(difference, vertical))
          ? vertical
          : horizontal;
      return {normal, intercept: (dot(normal, start) + dot(normal, end)) / 2};
    });
    const corners: Point[] = [];
    for (let point = 0; point < lines.length; point++) {
      const incoming = lines[(point + lines.length - 1) % lines.length];
      const outgoing = lines[point];
      const determinant = cross(incoming.normal, outgoing.normal);
      if (determinant === 0) {
        return footprint;
      }
      corners.push([
        (incoming.intercept * outgoing.normal[1] - incoming.normal[1] * outgoing.intercept) /
          determinant,
        (incoming.normal[0] * outgoing.intercept - incoming.intercept * outgoing.normal[0]) /
          determinant
      ]);
    }
    const originalArea = signedArea(ring);
    const snappedArea = signedArea(corners);
    if (originalArea * snappedArea <= 0) {
      return footprint;
    }
    const scale = Math.sqrt(originalArea / snappedArea);
    const center: Point = [
      corners.reduce((sum, corner) => sum + corner[0], 0) / corners.length,
      corners.reduce((sum, corner) => sum + corner[1], 0) / corners.length
    ];
    const corrected = corners.map<Point>(point => [
      center[0] + (point[0] - center[0]) * scale,
      center[1] + (point[1] - center[1]) * scale
    ]);
    if (
      corrected.some(
        (point, index) => Math.hypot(...subtract(point, ring[index])) > settings.maximumDisplacement
      ) ||
      maximumBearingChange(ring, corrected) > settings.angleTolerance ||
      !preservesRelativeArea(originalArea, signedArea(corrected), settings.areaTolerance)
    ) {
      return footprint;
    }
    candidate.push(corrected);
  }
  const filledArea = (rings: Footprint) =>
    Math.abs(signedArea(rings[0])) -
    rings.slice(1).reduce((sum, ring) => sum + Math.abs(signedArea(ring)), 0);
  return topologyIsSimple(candidate) &&
    preservesRelativeArea(filledArea(footprint), filledArea(candidate), settings.areaTolerance) &&
    footprintChanged(footprint, candidate)
    ? candidate
    : footprint;
}

export function packFootprints(
  footprints: readonly Footprint[],
  polygonCapacity: number,
  ringCapacity: number,
  vertexCapacity: number
) {
  const positions = new Float32Array(2 * vertexCapacity).fill(NaN);
  const ringOffsets = new Uint32Array(ringCapacity + 1).fill(0xffffffff);
  const polygonOffsets = new Uint32Array(polygonCapacity + 1).fill(0xffffffff);
  let ringCount = 0;
  let vertexCount = 0;
  ringOffsets[0] = 0;
  polygonOffsets[0] = 0;
  for (const [polygon, rings] of footprints.entries()) {
    for (const ring of rings) {
      for (const point of [...ring, ring[0]]) {
        positions.set(point, 2 * vertexCount++);
      }
      ringOffsets[++ringCount] = vertexCount;
    }
    polygonOffsets[polygon + 1] = ringCount;
  }
  return {positions, ringOffsets, polygonOffsets, count: footprints.length, ringCount, vertexCount};
}
