// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {INDEFINITE_XY_POINTS, NONFINITE_POINTS} from './splat-triplet-fixtures';
import type {Point, Triplet} from './splat-triplet-reference';

const REFERENCE: Triplet = [
  [2, -1, 4],
  [4, -1, 4],
  [2, 2, 4]
];
const COLLAPSED: Triplet = [
  [3, 1, 7],
  [3, 1, 7],
  [3, 1, 7]
];
const ZERO_VECTORS: Triplet = [
  [0, 0, 0],
  [0, 0, 0],
  [0, 0, 0]
];
const LARGE_CENTRE: Point = [2 ** 127, 0, 0];
const NEGATIVE_LARGE_CENTRE: Point = [-(2 ** 127), 0, 0];
const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;

/** Reassociation of the squared lengths can change the decoder's decision at the angular floor. */
export const AT_ANGULAR_THRESHOLD: Triplet = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 2 ** -12, 5 * 2 ** -26]
];

function collapseAt(centre: Point): Triplet {
  return [centre, centre, centre];
}

type TripletMotionCase = {
  name: string;
  deformed: Triplet;
  reference: Triplet;
  deformedMask?: number;
  referenceMask?: number;
  differentSource?: boolean;
  vectors: Triplet;
  rowStatus: number;
};

export const TRIPLET_MOTION_CASES: readonly TripletMotionCase[] = [
  {
    name: 'translation',
    deformed: [
      [7, -4, 6],
      [9, -4, 6],
      [7, -1, 6]
    ],
    reference: REFERENCE,
    deformedMask: 2,
    referenceMask: 4,
    vectors: [
      [5, -3, 2],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 3
  },
  {
    name: 'quarter turn about the Z axis',
    deformed: [
      [1, 2, 4],
      [1, 4, 4],
      [-2, 2, 4]
    ],
    reference: REFERENCE,
    // R(2, 0, 0) = (0, 2, 0) and R(0, 3, 0) = (-3, 0, 0).
    vectors: [
      [-1, 3, 0],
      [-2, 2, 0],
      [-3, -3, 0]
    ],
    rowStatus: 3
  },
  {
    name: 'shear and stretch',
    deformed: [
      [2, -1, 4],
      [6, -1, 4],
      [7, 5, -4]
    ],
    reference: REFERENCE,
    // The new second edge (5, 6, -8) projects to (0, 6, -8).
    vectors: [
      [0, 0, 0],
      [2, 0, 0],
      [0, 3, -8]
    ],
    rowStatus: 3
  },
  {
    name: 'reference shear',
    deformed: [
      [0, 0, 0],
      [2, 0, 0],
      [0, 3, 0]
    ],
    reference: [
      [0, 0, 0],
      [0, 1, 1],
      [2, 3, 1]
    ],
    // Projecting (2, 3, 1) perpendicular to (0, 1, 1) leaves (2, 1, -1).
    vectors: [
      [0, 0, 0],
      [2, -1, -1],
      [-2, 2, 1]
    ],
    rowStatus: 3
  },
  {
    name: 'deformed collapse',
    deformed: COLLAPSED,
    reference: REFERENCE,
    vectors: [
      [1, 2, 3],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 5
  },
  {
    name: 'reference collapse',
    deformed: REFERENCE,
    reference: COLLAPSED,
    vectors: [
      [-1, -2, -3],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 5
  },
  {
    name: 'deformed endpoint collapses when packed to float32',
    deformed: [
      [1, 0, 0],
      [1 + 2 ** -25, 0, 0],
      [1, 1, 0]
    ],
    reference: REFERENCE,
    vectors: [
      [-1, 1, -4],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 5
  },
  {
    name: 'nonfinite deformed point',
    deformed: NONFINITE_POINTS,
    reference: REFERENCE,
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'unusable reference covariance with degenerate deformation',
    deformed: COLLAPSED,
    reference: INDEFINITE_XY_POINTS,
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'unusable deformed covariance with usable reference',
    deformed: INDEFINITE_XY_POINTS,
    reference: REFERENCE,
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'different source IDs',
    deformed: REFERENCE,
    reference: REFERENCE,
    differentSource: true,
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'masked deformation with invalid points',
    deformed: NONFINITE_POINTS,
    reference: REFERENCE,
    deformedMask: 0,
    vectors: ZERO_VECTORS,
    rowStatus: 0
  },
  {
    name: 'masked reference with a different source ID',
    deformed: REFERENCE,
    reference: NONFINITE_POINTS,
    referenceMask: 0,
    differentSource: true,
    vectors: ZERO_VECTORS,
    rowStatus: 0
  },
  {
    name: 'centre difference of 2^128 between collapsed triplets',
    deformed: collapseAt(LARGE_CENTRE),
    reference: collapseAt(NEGATIVE_LARGE_CENTRE),
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'opposite-sign centres exactly at the finite headroom',
    deformed: collapseAt([0, 2 ** 127, 0]),
    reference: collapseAt([0, -(2 ** 127 - 2 ** 104), 0]),
    vectors: [
      [0, MAXIMUM_FLOAT32, 0],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 5
  },
  {
    name: 'out-of-range centre difference that rounds to the largest finite float32',
    deformed: collapseAt([0, 0, MAXIMUM_FLOAT32]),
    reference: collapseAt([0, 0, -(2 ** 100)]),
    vectors: ZERO_VECTORS,
    rowStatus: 8
  },
  {
    name: 'same-sign large centres have finite displacement',
    deformed: collapseAt([MAXIMUM_FLOAT32, 0, 0]),
    reference: collapseAt(LARGE_CENTRE),
    vectors: [
      [2 ** 127 - 2 ** 104, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ],
    rowStatus: 5
  },
  {
    name: 'reference edge outside the finite range takes precedence over collapse',
    deformed: REFERENCE,
    reference: [NEGATIVE_LARGE_CENTRE, LARGE_CENTRE, NEGATIVE_LARGE_CENTRE],
    vectors: ZERO_VECTORS,
    rowStatus: 8
  }
];
