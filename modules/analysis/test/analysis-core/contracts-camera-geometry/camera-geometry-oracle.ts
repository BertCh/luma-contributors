// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const HALF_SQRT_TWO = Math.SQRT1_2;
const SIN_SIXTY_DEGREES = Math.sqrt(3) / 2;

/** Each rotation follows from its action on the coordinate axes. */
export const POSE_RECORD_CASES = [
  {
    // Quarter turn about +Z: (X,Y,Z) -> (-Y,X,Z).
    matrix: [0, -1, 0, 3, 1, 0, 0, -2, 0, 0, 1, 5],
    quaternion: [0, 0, HALF_SQRT_TWO, HALF_SQRT_TWO, 3, -2, 5],
    // Solve for the source coordinates after subtracting (3,-2,5).
    inverse: [0, 1, 0, 2, -1, 0, 0, 3, 0, 0, 1, -5]
  },
  {
    // Half turn about +X: (X,Y,Z) -> (X,-Y,-Z).
    matrix: [1, 0, 0, -7, 0, -1, 0, 11, 0, 0, -1, 13],
    quaternion: [1, 0, 0, 0, -7, 11, 13],
    inverse: [1, 0, 0, 7, 0, -1, 0, 11, 0, 0, -1, 13]
  },
  {
    // Half turn about (0,1,-1)/sqrt(2): (X,Y,Z) -> (-X,-Z,-Y).
    matrix: [-1, 0, 0, 17, 0, 0, -1, 19, 0, -1, 0, 23],
    quaternion: [0, HALF_SQRT_TWO, -HALF_SQRT_TWO, 0, 17, 19, 23],
    inverse: [-1, 0, 0, 17, 0, 0, -1, 23, 0, -1, 0, 19]
  },
  {
    // Half turn about +Z: (X,Y,Z) -> (-X,-Y,Z).
    matrix: [-1, 0, 0, 29, 0, -1, 0, 31, 0, 0, 1, 37],
    quaternion: [0, 0, 1, 0, 29, 31, 37],
    inverse: [-1, 0, 0, 29, 0, -1, 0, 31, 0, 0, 1, -37]
  },
  {
    // 120 degrees about (1,1,1)/sqrt(3): (X,Y,Z) -> (Z,X,Y).
    matrix: [0, 0, 1, 41, 1, 0, 0, 43, 0, 1, 0, 47],
    quaternion: [0.5, 0.5, 0.5, 0.5, 41, 43, 47],
    inverse: [0, 1, 0, -43, 0, 0, 1, -47, 1, 0, 0, -41]
  },
  {
    // -120 degrees about Z. The largest quaternion component is negative under w >= 0.
    matrix: [-0.5, SIN_SIXTY_DEGREES, 0, 0, -SIN_SIXTY_DEGREES, -0.5, 0, 0, 0, 0, 1, 0],
    quaternion: [0, 0, -SIN_SIXTY_DEGREES, 0.5, 0, 0, 0],
    inverse: [-0.5, -SIN_SIXTY_DEGREES, 0, 0, SIN_SIXTY_DEGREES, -0.5, 0, 0, 0, 0, 1, 0]
  }
] as const;

// Quarter turn about +X followed by (7,11,-13): (X,Y,Z) -> (X+7,11-Z,Y-13).
export const SECOND_POSE = [1, 0, 0, 7, 0, 0, -1, 11, 0, 1, 0, -13] as const;

// Applying the +Z quarter turn record first gives (10-Y,6-Z,X-15).
export const COMPOSED_POSE = [0, -1, 0, 10, 0, 0, -1, 6, 1, 0, 0, -15] as const;

export const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] as const;

// The shear keeps determinant +1 while losing orthogonality.
export const DETERMINANT_ONE_SHEAR = [1, 0.25, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] as const;

// This perturbation stays within 0.002 in both Gram matrices. Two inversions restore the words.
export const NEAR_RIGID_POSE = [0.8, -0.6, 0, 0, 0.6005, 0.8, 0, 0, 0, 0, 1, 0] as const;

// The rows pass the 0.002 threshold, while the first column has squared norm 1.00300225.
export const ONE_SIDED_POSE = [0.8012, -0.6, 0, 0, 0.6009, 0.8, 0, 0, 0, 0, 1, 0] as const;
export const ONE_SIDED_POSE_TRANSPOSE = [
  0.8012, 0.6009, 0, 0, -0.6, 0.8, 0, 0, 0, 0, 1, 0
] as const;

// The upper boundary for y in q=(1,y,0,0) is sqrt(0.002). The outside word remains
// outside after truncating by at most 2^-24, although a float32 dot can round it inside.
export const QUATERNION_NORM_BOUNDARY_CASES = [
  {words: Float32Array.of(1, 0.0447213, 0, 0, 0, 0, 0), accepted: true},
  {words: Float32Array.of(1, 0.0447215, 0, 0, 0, 0, 0), accepted: false}
] as const;
