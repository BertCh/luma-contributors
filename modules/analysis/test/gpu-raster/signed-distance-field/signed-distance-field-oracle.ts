// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RasterGridAffine} from '../../../src/analysis-core/contracts/raster-grid';

type Point = readonly [number, number];
type Ring = readonly Point[];

export const MULTIPOLYGON_GRID: RasterGridAffine = {
  width: 9,
  height: 3,
  affine: [1, 0, 0, 0, -2, 6],
  pixelInterpretation: 'area'
};

export const MULTIPOLYGON_RINGS: readonly Ring[] = [
  [
    [0.25, 0.5],
    [4.25, 0.5],
    [4.25, 5.5],
    [0.25, 5.5]
  ],
  // Same orientation as the shell. This is a hole by parity.
  [
    [1, 2],
    [3, 2],
    [3, 4],
    [1, 4]
  ],
  [
    [5.25, 0.25],
    [8.25, 0.25],
    [5.25, 4.25]
  ]
];

// The second cell is 1 / hypot(8192, 8193) from the diagonal, but two f32 products
// of about 67 million cannot resolve their difference of one.
export const NEAR_DIAGONAL_GRID: RasterGridAffine = {
  width: 2,
  height: 1,
  affine: [8190, 0, 1, 8191, 1, 1],
  pixelInterpretation: 'point'
};
export const NEAR_DIAGONAL_RINGS: readonly Ring[] = [
  [
    [0, 0],
    [8192, 8193],
    [8192, 0]
  ]
];

export const NONZERO_CANCELLATION_GRID: RasterGridAffine = {
  width: 1,
  height: 1,
  affine: [1, 0, 8189, 0, 1, 8190],
  pixelInterpretation: 'point'
};

const LARGE_ORIGIN = 2 ** 55;
export const AFFINE_CANCELLATION_GRID: RasterGridAffine = {
  width: 2,
  height: 2,
  affine: [1, -LARGE_ORIGIN, LARGE_ORIGIN, 0, 1, 0],
  pixelInterpretation: 'point'
};

export const AFFINE_CANCELLATION_RINGS: readonly Ring[] = [
  [
    [0.5, 0],
    [1.5, 0],
    [1.5, 2],
    [0.5, 2]
  ]
];

export const LONG_EDGE_GRID: RasterGridAffine = {
  width: 1,
  height: 1,
  affine: [1, 0, 1, 0, 1, 0],
  pixelInterpretation: 'point'
};

export const LONG_EDGE_RINGS: readonly Ring[] = [
  [
    [2 ** 60, 0],
    [0, 0],
    [0, 10]
  ]
];

// Represent a finite double as an integer multiple of the smallest positive binary64.
const coordinateBits = new DataView(new ArrayBuffer(8));
const COORDINATE_SCALE = 1074;
function getCoordinateInteger(value: number): bigint {
  coordinateBits.setFloat64(0, value);
  const word = coordinateBits.getBigUint64(0);
  const exponent = Number((word >> 52n) & 2047n);
  const fraction = word & ((1n << 52n) - 1n);
  const magnitude = exponent ? ((1n << 52n) | fraction) << BigInt(exponent - 1) : fraction;
  return word >> 63n ? -magnitude : magnitude;
}

function getAffineCoordinate(
  origin: number,
  localOrigin: number,
  columnStep: number,
  column: number,
  rowStep: number,
  row: number
): number {
  const sum =
    ((getCoordinateInteger(origin) - getCoordinateInteger(localOrigin)) <<
      BigInt(COORDINATE_SCALE)) +
    getCoordinateInteger(columnStep) * getCoordinateInteger(column) +
    getCoordinateInteger(rowStep) * getCoordinateInteger(row);
  if (sum === 0n) return 0;
  // Each product has twice the coordinate scale. Round the exact sum once to binary64.
  const magnitude = sum < 0n ? -sum : sum;
  const shift = BigInt(Math.max(COORDINATE_SCALE, magnitude.toString(2).length - 53));
  let significand = magnitude >> shift;
  const remainder = magnitude - (significand << shift);
  const midpoint = 1n << (shift - 1n);
  if (remainder > midpoint || (remainder === midpoint && (significand & 1n) !== 0n)) {
    significand++;
  }
  const coordinate = Number(significand) * 2 ** (Number(shift) - 2 * COORDINATE_SCALE);
  return sum < 0n ? -coordinate : coordinate;
}

function getExactOrientation(
  x: number,
  y: number,
  startX: number,
  startY: number,
  endX: number,
  endY: number
): bigint {
  const [startXInteger, startYInteger, endXInteger, endYInteger, xInteger, yInteger] = [
    startX,
    startY,
    endX,
    endY,
    x,
    y
  ].map(getCoordinateInteger);
  return (
    (endXInteger - startXInteger) * (yInteger - startYInteger) -
    (endYInteger - startYInteger) * (xInteger - startXInteger)
  );
}

export function packRings(rings: readonly Ring[]) {
  const positions = Float32Array.from(rings.flatMap(ring => ring.flat()));
  let nextOffset = 0;
  const ringOffsets = Uint32Array.of(0, ...rings.map(ring => (nextOffset += ring.length)));
  return {positions, ringOffsets};
}

/** Exact dyadic affine summation and segment predicates, with independent float64 projection. */
export function computeSignedDistanceOracle(
  grid: RasterGridAffine,
  rings: readonly Ring[],
  maximumDistance = Infinity,
  localOrigin: Point = [0, 0]
): number[] {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const pixelShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  return Array.from({length: grid.width * grid.height}, (_, index) => {
    if (rings.length === 0) return NaN;
    const column = (index % grid.width) + pixelShift;
    const row = Math.floor(index / grid.width) + pixelShift;
    const x = getAffineCoordinate(originX, localOrigin[0], columnX, column, rowX, row);
    const y = getAffineCoordinate(originY, localOrigin[1], columnY, column, rowY, row);
    let inside = false;
    let distance = maximumDistance;
    for (const ring of rings) {
      for (const [indexInRing, [startX, startY]] of ring.entries()) {
        const [endX, endY] = ring[(indexInRing + 1) % ring.length];
        const inBounds =
          x >= Math.min(startX, endX) &&
          x <= Math.max(startX, endX) &&
          y >= Math.min(startY, endY) &&
          y <= Math.max(startY, endY);
        const crossesRow = startY > y !== endY > y;
        if (inBounds || (crossesRow && x <= Math.max(startX, endX))) {
          const orientation = getExactOrientation(x, y, startX, startY, endX, endY);
          if (inBounds && orientation === 0n) return 0;
          if (
            crossesRow &&
            ((endY > startY && orientation > 0n) || (endY < startY && orientation < 0n))
          ) {
            inside = !inside;
          }
        }
        const deltaX = endX - startX;
        const deltaY = endY - startY;
        const squared = deltaX ** 2 + deltaY ** 2;
        const projection = squared
          ? Math.max(0, Math.min(1, ((x - startX) * deltaX + (y - startY) * deltaY) / squared))
          : 0;
        distance = Math.min(
          distance,
          Math.hypot(x - (startX + projection * deltaX), y - (startY + projection * deltaY))
        );
      }
    }
    return distance === 0 ? 0 : inside ? -distance : distance;
  });
}
