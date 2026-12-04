// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Matrix, Point, Quaternion, Triplet} from './splat-triplet-reference';

const IDENTITY_ROTATION: Quaternion = [1, 0, 0, 0];

type SceneRow = {
  centre: Point;
  scales: Point;
  rotation: Quaternion;
  mask: number;
  materialId: number;
  sourceId: number;
};

export const ROUNDING_LIMIT_ROW: SceneRow = {
  centre: [8192, 8192, 0],
  scales: [3 / 2048, 3 / 2048, 0],
  rotation: IDENTITY_ROTATION,
  mask: 1,
  materialId: 4,
  sourceId: 15
};

export const SCENE_ROWS: readonly SceneRow[] = [
  // A non-unit quaternion rotating the XY plane, with cos=3/5 and sin=4/5.
  {
    centre: [3, -2, 5],
    scales: [2, 1, 0],
    rotation: [4, 0, 0, 2],
    mask: 2,
    materialId: 7,
    sourceId: 91
  },
  // The cyclic quaternion maps local Y to scene Z and local Z to scene X.
  {
    centre: [0, 1, 2],
    scales: [0.125, 3, 2],
    rotation: [1, 1, 1, 1],
    mask: 1,
    materialId: 7,
    sourceId: 0xffffffff
  },
  {
    centre: [1, 2, 3],
    scales: [2, 0, 4],
    rotation: IDENTITY_ROTATION,
    mask: 1,
    materialId: 9,
    sourceId: 40
  },
  {
    centre: [-1, 0, 2],
    scales: [1, 1, 2],
    rotation: IDENTITY_ROTATION,
    mask: 1,
    materialId: 0x80000001,
    sourceId: 5
  },
  {
    centre: [NaN, 0, 0],
    scales: [2, 1, 0],
    rotation: IDENTITY_ROTATION,
    mask: 0,
    materialId: 9,
    sourceId: 18
  },
  {
    centre: [2 ** 26, 2 ** 26, 0],
    scales: [1, 1, 0],
    rotation: IDENTITY_ROTATION,
    mask: 1,
    materialId: 2,
    sourceId: 17
  },
  {
    centre: [0, 0, 0],
    scales: [1, 2, 0],
    rotation: [0, 0, 0, 0],
    mask: 1,
    materialId: 0xffffffff,
    sourceId: 16
  },
  ROUNDING_LIMIT_ROW
];

// Σ = 4 (0.6, 0.8, 0)(0.6, 0.8, 0)^T + (-0.8, 0.6, 0)(-0.8, 0.6, 0)^T.
export const SOURCE_COVARIANCE: Matrix = [
  [2.08, 1.44, 0],
  [1.44, 2.92, 0],
  [0, 0, 0]
];

export const ORTHOGONAL_CASES: readonly {
  linear: Matrix;
  translation: Point;
  expectedNormal: Point;
}[] = [
  // A rigid rotation moving the XY plane into the YZ plane, with a nonzero yz covariance.
  {
    linear: [
      [0, 0, 1],
      [1, 0, 0],
      [0, 1, 0]
    ],
    translation: [-4, 6, 2],
    expectedNormal: [1, 0, 0]
  },
  {
    linear: [
      [-1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    translation: [2, 0, 0],
    expectedNormal: [0, 0, -1]
  }
];

export const SHEARED_POINTS: Triplet = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0]
];
export const TILTED_SHEARED_POINTS: Triplet = [
  [0, 0, 0],
  [1, 1, 1],
  [2, 3, -2]
];
export const INDEFINITE_XY_POINTS: Triplet = [
  [0, 0, 0],
  [1, 1 + 2 ** -13, 0],
  [0, 2 ** -13, 0]
];
export const ROUNDED_RANK_ONE_POINTS: Triplet = [
  [0, 0, 0],
  [1, 1, 0],
  [0, 2 ** -13, 0]
];
export const INDEFINITE_TILTED_POINTS: Triplet = [
  [0, 0, 0],
  [1, 1 + 2 ** -13, 1],
  [1 / 8, 0, -1 / 8]
];
export const COLLAPSED_POINTS: Triplet = [
  [3, -1, 7],
  [5, -1, 7],
  [8, -1, 7]
];
export const ALMOST_COLLINEAR_POINTS: Triplet = [
  [0, 0, 0],
  [1, 0, 0],
  [2, 2 ** -16, 0]
];
export const NONFINITE_POINTS: Triplet = [
  [1, 2, 3],
  [NaN, 0, 0],
  [0, 1, 0]
];
export const OUT_OF_RANGE_POINTS: Triplet = [
  [0, 0, 0],
  [2 ** 64, 0, 0],
  [0, 2, 0]
];
export const SMALL_ORTHOGONAL_POINTS: Triplet = [
  [0, 0, 0],
  [2 ** -60, 0, 0],
  [0, 2 ** -59, 0]
];
export const ROUNDED_MAXIMUM_EDGE_POINTS: Triplet = [
  [-(2 ** 30), 0, 0],
  [2 ** 63, 0, 0],
  [-(2 ** 30), 1, 0]
];
