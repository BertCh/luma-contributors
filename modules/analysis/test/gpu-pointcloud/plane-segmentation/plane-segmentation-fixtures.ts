// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Plane, Point} from './plane-segmentation-reference';

/** Original geometry with roof, wall and outlier interleaved. */
export const ANALYTIC_ROOF_POINTS: readonly Point[] = [
  [-2, -2, 1],
  [7, -3, -1],
  [0, -2, 2],
  [2, -2, 3],
  [7, 4, 0],
  [-2, 0, 1],
  [11, 9, -8],
  [0, 0, 2],
  [7, -1, 2],
  [2, 0, 3],
  [-2, 2, 1],
  [0, 2, 2],
  [7, 2, 4],
  [2, 2, 3]
];

/** The exact roof is z = 2 + x / 2. */
export const ANALYTIC_ROOF_DISTANCE_THRESHOLD = 0.03125;
export const ANALYTIC_ROOF_INLIERS = [0, 2, 3, 5, 7, 9, 10, 11, 13];
export const ANALYTIC_ROOF_PLANE: Plane = [
  -1 / Math.sqrt(5),
  0,
  2 / Math.sqrt(5),
  -4 / Math.sqrt(5)
];

/** Move the roof center by 1/64, so the Open3D refit and winning triangle can differ. */
export const OPEN3D_NOISY_ROOF_POINTS: readonly Point[] = ANALYTIC_ROOF_POINTS.map<Point>(
  (point, row) => (row === 7 ? [0, 0, 2 + 1 / 64] : point)
);

export const ZERO_ANGLE_FIXTURES: readonly {
  points: readonly Point[];
  normals: readonly Point[];
  sourceRows: number[];
}[] = [
  {
    points: [
      [0, 0, 0],
      [64, 0, 0],
      [0, 41, 0],
      [64, 41, 0]
    ],
    normals: [
      [0, 0, 1],
      [0, 0, -3],
      [0, 0, 1],
      [0, 1 / 128, 1]
    ],
    sourceRows: [0, 1, 2]
  },
  {
    points: [
      [0, 0, 0],
      [2, 2, 0],
      [0, 1, 1],
      [2, 3, 1]
    ],
    normals: [
      [1, -1, 1],
      [-7, 7, -7],
      [2, -2, 2],
      [1, -1, 1 + 1 / 128]
    ],
    sourceRows: [0, 1, 2]
  },
  {
    // The area direction is (-7, -8, 7) / 64 before unit normalization.
    points: [
      [0, 0, 0],
      [1, 0, 1],
      [0, 7, 8]
    ],
    normals: [
      [-7, -8, 7],
      [7, 8, -7],
      [-7, -8, 7]
    ],
    sourceRows: [0, 1, 2]
  }
];
/** First draw is [0, 1, 2] in both the staging and dedicated plane domains. */
export const ZERO_ANGLE_SEED = 23;

export const FAR_ORIGIN_TRIANGLE: readonly Point[] = [
  [98304, 0, 0],
  [98305, 1, 0],
  [98304, 0, 1]
];

export const HORIZONTAL_ROOF_POINTS: readonly Point[] = [
  [-2, -2, 2],
  [0, -2, 2],
  [2, -2, 2],
  [-2, 0, 2],
  [0, 0, 2],
  [2, 0, 2],
  [-2, 2, 2],
  [0, 2, 2],
  [2, 2, 2]
];
export const NOISY_ROOF_DISTANCE_THRESHOLD = 0.125;
export const NOISY_ROOF_POINTS: readonly Point[] = [
  ...HORIZONTAL_ROOF_POINTS,
  [0, 0, 2 + NOISY_ROOF_DISTANCE_THRESHOLD],
  [0, 0, 2 - NOISY_ROOF_DISTANCE_THRESHOLD]
];

export const TETRAHEDRON_POINTS: readonly Point[] = [
  [0, 0, 0],
  [2, 0, 0],
  [0, 2, 0],
  [0, 0, 2]
];
export const TETRAHEDRON_ERROR_RANKING_SEED = 19;

export const COLLINEAR_POINTS: readonly Point[] = [
  [0, 0, 0],
  [1, 2, 3],
  [2, 4, 6],
  [2, 4, 6]
];
