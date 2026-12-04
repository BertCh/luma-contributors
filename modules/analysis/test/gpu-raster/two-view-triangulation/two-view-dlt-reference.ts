// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ReferenceCamera} from './two-view-triangulation-reference';

type Point = readonly [number, number, number];
type Pixel = readonly [number, number];
type CalibratedCamera = ReferenceCamera & {center: Point};
type CameraPair = readonly [CalibratedCamera, CalibratedCamera];

const dot = (left: readonly number[], right: readonly number[]) =>
  left.reduce((sum, value, index) => sum + value * right[index], 0);

/** Float64 SVD by one-sided orthogonalization of A itself. This never forms A^T A. */
function solveHomogeneousLeastSquares(equations: number[][]) {
  const columns = equations[0].map((_value, column) => equations.map(row => row[column]));
  const basis = columns.map((values, column) =>
    values.map((_value, row) => Number(row === column))
  );
  for (let sweep = 0; sweep < 64; sweep++) {
    let rotated = false;
    for (let left = 0; left < 4; left++) {
      for (let right = left + 1; right < 4; right++) {
        const coupling = dot(columns[left], columns[right]);
        const leftSquared = dot(columns[left], columns[left]);
        const rightSquared = dot(columns[right], columns[right]);
        if (Math.abs(coupling) <= 1e-14 * Math.sqrt(leftSquared * rightSquared) + 1e-30) continue;
        const difference = rightSquared - leftSquared;
        const angle =
          Math.atan2(2 * (difference < 0 ? -coupling : coupling), Math.abs(difference)) / 2;
        const cosine = Math.cos(angle);
        const sine = Math.sin(angle);
        for (const matrix of [columns, basis]) {
          const first = matrix[left];
          const second = matrix[right];
          matrix[left] = first.map((value, row) => cosine * value - sine * second[row]);
          matrix[right] = second.map((value, row) => sine * first[row] + cosine * value);
        }
        rotated = true;
      }
    }
    if (!rotated) {
      const squaredNorms = columns.map(column => dot(column, column));
      const [first, second, , last] = [0, 1, 2, 3].sort(
        (left, right) => squaredNorms[left] - squaredNorms[right]
      );
      return {
        homogeneous: basis[first],
        relativeEigengap: (squaredNorms[second] - squaredNorms[first]) / squaredNorms[last]
      };
    }
  }
  throw new Error('DLT reference did not orthogonalize the four columns');
}

/** Builds each normalized 3×4 projection by composing the supplied Float64 camera and frame. */
export function triangulateDltReference(cameras: CameraPair, leftPixel: Pixel, rightPixel: Pixel) {
  const [left, right] = cameras;
  const center = left.center.map((value, axis) => (value + right.center[axis]) / 2);
  const scale = Math.hypot(...left.center.map((value, axis) => right.center[axis] - value));
  const pixels = [leftPixel, rightPixel];
  const equations = cameras.flatMap(({intrinsics, extrinsics}, side) => {
    const projection = [0, 4, 8].map(base => {
      const row = extrinsics.slice(base, base + 4);
      return [...row.slice(0, 3), dot(row, [...center, 1]) / scale];
    });
    const normalizedRow = (pixels[side][1] - intrinsics[5]) / intrinsics[4];
    const normalizedColumn =
      (pixels[side][0] - intrinsics[2] - normalizedRow * intrinsics[1]) / intrinsics[0];
    return [normalizedColumn, normalizedRow].map((value, axis) =>
      projection[axis].map((entry, component) => entry - value * projection[2][component])
    );
  });
  const {homogeneous, relativeEigengap} = solveHomogeneousLeastSquares(equations);
  const [worldX, worldY, worldZ] = center.map(
    (value, axis) => value + (scale * homogeneous[axis]) / homogeneous[3]
  );
  return {
    point: [worldX, worldY, worldZ] as Point,
    homogeneousScale: Math.abs(homogeneous[3]),
    relativeEigengap
  };
}

/** The right camera turns 90 degrees about Z. Both views have skew and unequal focal lengths. */
export function makeDltCameraPair(baseline = 1): CameraPair {
  return [
    {
      center: [0, 0, 0],
      intrinsics: [16, 4, 8, 0, 32, 12, 0, 0, 1],
      extrinsics: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    },
    {
      center: [baseline, 0, 0],
      intrinsics: [32, -8, 6, 0, 16, 4, 0, 0, 1],
      extrinsics: [0, -1, 0, 0, 1, 0, 0, -baseline, 0, 0, 1, 0]
    }
  ];
}

export function makeForwardDltCameraPair(): CameraPair {
  const [left, right] = makeDltCameraPair();
  return [
    left,
    {
      ...right,
      center: [0, 0, 1],
      extrinsics: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -1]
    }
  ];
}
