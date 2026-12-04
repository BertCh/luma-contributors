// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const TIN_GRID: GPURasterMetadata = {
  width: 6,
  height: 6,
  affine: [1, 0, -0.5, 0, -1, 4.5],
  pixelInterpretation: 'area'
};

// The second row duplicates the first with a different scalar. Neither of the two
// circumcircles through the shared diagonal (0, 4) contains the remaining site.
export const TIN_POSITIONS = Float32Array.of(0, 0, 0, 0, 4, 0, 0, 4, 3, 3);
export const TIN_TRIANGLES = Uint32Array.of(0, 2, 4, 0, 4, 3);
export const PLANE_VALUES = Float32Array.of(7, 999, 15, -5, 4);
export const PIECEWISE_VALUES = Float32Array.of(0, 999, 8, 12, 0);

// Integer cell centers, top to bottom. The lower simplex is 2*(x-y), the upper
// simplex is 3*(y-x), and both are zero on the diagonal. Null denotes the exterior.
// The companion SciPy script checks these hand-derived tables independently.
export const PLANE_EXPECTED = [
  -5,
  null,
  null,
  null,
  null,
  null,
  -2,
  0,
  2,
  4,
  null,
  null,
  1,
  3,
  5,
  7,
  null,
  null,
  4,
  6,
  8,
  10,
  null,
  null,
  7,
  9,
  11,
  13,
  15,
  null,
  null,
  null,
  null,
  null,
  null,
  null
];
export const PIECEWISE_EXPECTED = [
  12,
  null,
  null,
  null,
  null,
  null,
  9,
  6,
  3,
  0,
  null,
  null,
  6,
  3,
  0,
  2,
  null,
  null,
  3,
  0,
  2,
  4,
  null,
  null,
  0,
  2,
  4,
  6,
  8,
  null,
  null,
  null,
  null,
  null,
  null,
  null
];
export const SINGLE_TRIANGLE_EXPECTED = [
  null,
  null,
  null,
  null,
  null,
  null,
  null,
  null,
  null,
  0,
  null,
  null,
  null,
  null,
  0,
  2,
  null,
  null,
  null,
  0,
  2,
  4,
  null,
  null,
  0,
  2,
  4,
  6,
  8,
  null,
  null,
  null,
  null,
  null,
  null,
  null
];

export const SLENDER_POSITIONS = Float32Array.of(0, 0, 8192, 8191, 8193, 8192);
export const SLENDER_VALUES = Float32Array.of(2, 14, 6);
export const SLENDER_GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [0, 1, 6144.25, 1 / 2048, 0, 6143.5],
  pixelInterpretation: 'point'
};

export const ROUNDED_HULL_GRID: GPURasterMetadata = {
  width: 1,
  height: 1,
  affine: [1 / 32, 0, 1_000_000, 0, 1, 0],
  pixelInterpretation: 'area'
};
export const ROUNDED_HULL_POSITIONS = Float32Array.of(999_999, 0, 1_000_000, 0, 1_000_000, 2);

export const MALFORMED_POSITIONS = Float32Array.of(...TIN_POSITIONS, 2, 0, 1, 1, NaN, 2);
export const MALFORMED_VALUES = Float32Array.of(...PIECEWISE_VALUES, 3, Infinity, 1);
export const MALFORMED_TRIANGLES = Uint32Array.of(
  0,
  2,
  4, // usable simplex
  0,
  2,
  5, // distinct collinear sites
  0,
  1,
  4, // coincident sites
  0,
  3,
  4, // clockwise upper simplex
  0xffffffff,
  2,
  4, // out-of-range index
  0,
  2,
  6, // infinite scalar at one site
  0,
  2,
  7, // nonfinite coordinate at one site
  0,
  4,
  3 // a usable-looking row beyond the live prefix
);

/**
 * Small binary64 oracle. Solves the two-coordinate linear system in a local edge basis, then
 * evaluates the scalar plane. The shader uses three signed subtriangle areas instead.
 */
export function computeTinGridOracle(
  grid: GPURasterMetadata,
  positions: Float32Array,
  values: Float32Array,
  triangles: Uint32Array,
  count: number
): {values: (number | null)[]; validity: number[]; invalidCount: number} {
  const planes: {
    first: number;
    second: number;
    third: number;
    x: number;
    y: number;
    secondX: number;
    secondY: number;
    thirdX: number;
    thirdY: number;
    determinant: number;
  }[] = [];
  let invalidCount = 0;
  for (let triangle = 0; triangle < count; triangle++) {
    const [first, second, third] = triangles.subarray(triangle * 3, triangle * 3 + 3);
    const x = positions[2 * first];
    const y = positions[2 * first + 1];
    const secondX = positions[2 * second] - x;
    const secondY = positions[2 * second + 1] - y;
    const thirdX = positions[2 * third] - x;
    const thirdY = positions[2 * third + 1] - y;
    const determinant = secondX * thirdY - secondY * thirdX;
    if (
      !Number.isFinite(determinant) ||
      determinant <= 0 ||
      ![values[first], values[second], values[third]].every(Number.isFinite)
    ) {
      invalidCount++;
      continue;
    }
    planes.push({first, second, third, x, y, secondX, secondY, thirdX, thirdY, determinant});
  }
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const result = Array.from({length: grid.width * grid.height}, (_, cell): number | null => {
    const column = (cell % grid.width) + shift;
    const row = Math.floor(cell / grid.width) + shift;
    const x = originX + (column * columnX + row * rowX);
    const y = originY + (column * columnY + row * rowY);
    for (const plane of planes) {
      const deltaX = x - plane.x;
      const deltaY = y - plane.y;
      const secondWeight = (deltaX * plane.thirdY - deltaY * plane.thirdX) / plane.determinant;
      const thirdWeight = (plane.secondX * deltaY - plane.secondY * deltaX) / plane.determinant;
      if (secondWeight >= 0 && thirdWeight >= 0 && secondWeight + thirdWeight <= 1) {
        const base = values[plane.first];
        return (
          base +
          secondWeight * (values[plane.second] - base) +
          thirdWeight * (values[plane.third] - base)
        );
      }
    }
    return null;
  });
  return {values: result, validity: result.map(value => Number(value !== null)), invalidCount};
}
