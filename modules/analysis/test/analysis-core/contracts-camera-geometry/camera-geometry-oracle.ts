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

/** Deterministic asymmetric poses constructed by rotating basis vectors with Rodrigues' formula. */
export function getSeededCameraCases() {
  let seed = 0xc7a45cc2;
  function uniform() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  }
  type Vector = readonly [number, number, number];
  const basis: readonly Vector[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
  return Array.from({length: 24}, (_, index) => {
    const axis: Vector = [0.2 + uniform(), uniform() - 0.85, uniform() - 0.35];
    const length = Math.hypot(...axis);
    const [axisX, axisY, axisZ] = axis.map(value => value / length);
    const angle = (index % 2 === 0 ? -1 : 1) * (0.35 + uniform() * 2);
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    function rotate([x, y, z]: Vector, direction = 1): Vector {
      const axialComponent = (axisX * x + axisY * y + axisZ * z) * (1 - cosine);
      return [
        cosine * x + (axisY * z - axisZ * y) * sine * direction + axisX * axialComponent,
        cosine * y + (axisZ * x - axisX * z) * sine * direction + axisY * axialComponent,
        cosine * z + (axisX * y - axisY * x) * sine * direction + axisZ * axialComponent
      ];
    }
    const translation: Vector = [1 - uniform() * 2, 2 + uniform(), -2 - uniform()];
    const columns = basis.map(vector => rotate(vector));
    const inverseColumns = basis.map(vector => rotate(vector, -1));
    const inverseTranslation = rotate([-translation[0], -translation[1], -translation[2]], -1);
    const matrix = translation.flatMap((value, row) => [
      ...columns.map(column => column[row]),
      value
    ]);
    const inverse = inverseTranslation.flatMap((value, row) => [
      ...inverseColumns.map(column => column[row]),
      value
    ]);
    const halfSine = Math.sin(angle / 2);
    const quaternion = [
      axisX * halfSine,
      axisY * halfSine,
      axisZ * halfSine,
      Math.cos(angle / 2),
      ...translation
    ];
    const rotation = matrix.filter((_, word) => word % 4 !== 3);
    const point: Vector = [-3 * uniform(), 2 + uniform(), 4 + 2 * uniform()];
    const applyPose = (vector: Vector): Vector => {
      const [x, y, z] = rotate(vector);
      return [x + translation[0], y + translation[1], z + translation[2]];
    };
    const worldPoint = applyPose(point);
    const twicePoint = applyPose(worldPoint);
    const intrinsics = [40 + 10 * uniform(), 23 + 5 * uniform(), -0.5 + uniform(), 9 + uniform()];
    const [focalX, focalY, centreX, centreY] = intrinsics;
    const pixel: readonly [number, number] = [
      (point[0] * focalX) / point[2] + centreX,
      (point[1] * focalY) / point[2] + centreY
    ];
    return {
      matrix,
      inverse,
      quaternion,
      rotation,
      translation,
      point,
      worldPoint,
      twicePoint,
      intrinsics,
      pixel
    };
  });
}

/** The exact product of the packed diagonal and shear is below 0.002; binary32 rounds it up. */
export const ROUNDED_GRAM_BOUNDARY_POSE = Float32Array.of(
  0.9999979734420776,
  0.0020000040531158447,
  0,
  0,
  0,
  0.9999979734420776,
  0,
  0,
  0,
  0,
  1,
  0
);
