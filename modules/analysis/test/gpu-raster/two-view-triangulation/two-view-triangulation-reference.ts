// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number, number];
type Pixel = readonly [number, number];

export type ReferenceCamera = {
  intrinsics: readonly number[];
  extrinsics: readonly number[];
};

const dot = (first: readonly number[], second: readonly number[]) =>
  first.reduce((sum, value, index) => sum + value * second[index], 0);
const subtract = (first: Point, second: Point): Point => [
  first[0] - second[0],
  first[1] - second[1],
  first[2] - second[2]
];
const norm = (point: Point) => Math.hypot(...point);

function unit(point: Point): Point {
  const length = norm(point);
  return [point[0] / length, point[1] / length, point[2] / length];
}

function projectCameraPoint(camera: ReferenceCamera, cameraPoint: Point): Pixel {
  const matrix = camera.intrinsics;
  const scale = dot(matrix.slice(6, 9), cameraPoint);
  return [
    dot(matrix.slice(0, 3), cameraPoint) / scale,
    dot(matrix.slice(3, 6), cameraPoint) / scale
  ];
}

function toCamera(camera: ReferenceCamera, point: Point): Point {
  const matrix = camera.extrinsics;
  const homogeneous = [...point, 1];
  return [
    dot(matrix.slice(0, 4), homogeneous),
    dot(matrix.slice(4, 8), homogeneous),
    dot(matrix.slice(8, 12), homogeneous)
  ];
}

export function projectWorldPoint(camera: ReferenceCamera, point: Point): Pixel {
  return projectCameraPoint(camera, toCamera(camera, point));
}

/** Pivoted Gauss-Jordan solve for R * worldVector = cameraVector. */
function solveWorldVector(extrinsics: readonly number[], cameraVector: Point): Point {
  const augmented = cameraVector.map((value, row) => [
    ...extrinsics.slice(row * 4, row * 4 + 3),
    value
  ]);
  for (let column = 0; column < 3; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < 3; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivotRow][column])) pivotRow = row;
    }
    const pivot = augmented[pivotRow][column];
    if (pivot === 0) throw new Error('Reference camera linear transform must be invertible');
    const pivotValues = augmented[pivotRow].map(value => value / pivot);
    augmented[pivotRow] = augmented[column];
    augmented[column] = pivotValues;
    for (let row = 0; row < 3; row++) {
      if (row === column) continue;
      const factor = augmented[row][column];
      augmented[row] = augmented[row].map((value, index) => value - factor * pivotValues[index]);
    }
  }
  return [augmented[0][3], augmented[1][3], augmented[2][3]];
}

function worldLine(camera: ReferenceCamera, pixel: Pixel) {
  const intrinsic = camera.intrinsics;
  const extrinsic = camera.extrinsics;
  const sensorRow = (pixel[1] - intrinsic[5]) / intrinsic[4];
  const sensorColumn = (pixel[0] - intrinsic[2] - intrinsic[1] * sensorRow) / intrinsic[0];
  return {
    origin: solveWorldVector(extrinsic, [-extrinsic[3], -extrinsic[7], -extrinsic[11]]),
    direction: unit(solveWorldVector(extrinsic, [sensorColumn, sensorRow, 1]))
  };
}

export function makeHorizontalCamera(
  center: number,
  focalLength: number,
  scale = 1
): ReferenceCamera {
  return {
    intrinsics: [focalLength, 0, 0, 0, focalLength, 0, 0, 0, 1],
    extrinsics: [scale, 0, 0, -center * scale, 0, scale, 0, 0, 0, 0, scale, 0]
  };
}

function residual(camera: ReferenceCamera, cameraPoint: Point, pixel: Pixel) {
  if (cameraPoint[2] === 0) return NaN;
  const projected = projectCameraPoint(camera, cameraPoint);
  return Math.hypot(projected[0] - pixel[0], projected[1] - pixel[1]);
}

export function missingReference() {
  return {
    point: [NaN, NaN, NaN, 0],
    depths: [NaN, NaN],
    parallax: NaN,
    reprojectionResiduals: [NaN, NaN]
  };
}

/**
 * Float64 test oracle. Solve [leftDirection, -rightDirection] times two line distances
 * against the center displacement using Gram-Schmidt QR. This checks the GPU cross-product
 * solver with a different factorization. Compute the angle from chord lengths of unit rays.
 */
export function triangulateReference(
  left: ReferenceCamera,
  right: ReferenceCamera,
  leftPixel: Pixel,
  rightPixel: Pixel
) {
  const result = missingReference();
  if (![...leftPixel, ...rightPixel].every(Number.isFinite)) return result;

  const first = worldLine(left, leftPixel);
  const second = worldLine(right, rightPixel);
  const firstBasis = first.direction;
  const oppositeSecond: Point = [-second.direction[0], -second.direction[1], -second.direction[2]];
  const displacement = subtract(second.origin, first.origin);
  if (norm(displacement) === 0) return result;

  const diagonal = dot(firstBasis, oppositeSecond);
  const perpendicular: Point = [
    oppositeSecond[0] - diagonal * firstBasis[0],
    oppositeSecond[1] - diagonal * firstBasis[1],
    oppositeSecond[2] - diagonal * firstBasis[2]
  ];
  const sine = norm(perpendicular);
  const difference = norm(subtract(firstBasis, second.direction));
  const sum = norm(subtract(firstBasis, oppositeSecond));
  result.parallax = 2 * Math.atan2(Math.min(difference, sum), Math.max(difference, sum));
  if (sine <= 1e-6) return result;

  const distanceRight = dot(unit(perpendicular), displacement) / sine;
  const distanceLeft = dot(firstBasis, displacement) - diagonal * distanceRight;
  const midpoint = (axis: number) =>
    (first.origin[axis] +
      distanceLeft * first.direction[axis] +
      second.origin[axis] +
      distanceRight * second.direction[axis]) /
    2;
  const point: Point = [midpoint(0), midpoint(1), midpoint(2)];
  const leftPosition = toCamera(left, point);
  const rightPosition = toCamera(right, point);
  result.point = [...point, 0];
  result.depths = [leftPosition[2], rightPosition[2]];
  result.reprojectionResiduals = [
    residual(left, leftPosition, leftPixel),
    residual(right, rightPosition, rightPixel)
  ];
  return result;
}

export function makeTriangulationFixture() {
  const cameras: ReferenceCamera[] = [
    {
      intrinsics: [32, 4, 17, -0, 24, 13, 0, 0, 1],
      extrinsics: [1, 0, 0, -0, 0, 1, 0, -0, 0, 0, 1, -0]
    },
    {
      intrinsics: [16, -3, 11, 0, 27, 9, -0, 0, 1],
      extrinsics: [0, -1, 0, -0, 1, 0, 0, -2, 0, 0, 1, 0]
    },
    {
      intrinsics: [22, 2, 15, 0, 30, 8, 0, -0, 1],
      extrinsics: [-1, 0, 0, 1, 0, 1, 0, -0, 0, 0, -1, 6]
    }
  ];
  function observe(left: number, right: number, point: Point): number[] {
    return [
      ...projectWorldPoint(cameras[left], point),
      ...projectWorldPoint(cameras[right], point)
    ];
  }
  const skewed = observe(1, 0, [0.5, 0.25, 4]);
  skewed[0] += 16;
  const observations = new Float32Array([
    ...observe(0, 1, [0.5, 0.25, 4]),
    ...observe(1, 0, [0.5, 0.25, 4]),
    11,
    9,
    17,
    13,
    ...observe(1, 0, [0.5, 0.25, -4]),
    ...skewed,
    ...observe(1, 0, [0.5, 0.25, 128]),
    ...observe(1, 0, [0.25, -0.5, 2]),
    ...observe(1, 0, [1, 0.5, 3]),
    NaN,
    9,
    17,
    13,
    ...observe(2, 0, [1, 0.25, 3]),
    ...observe(2, 0, [0.75, 0.5, 8])
  ]);
  const featureIds = new Uint32Array([
    11, 33, 0xf1234567, 731, 61, 21, 81, 92, 34, 40, 67, 78, 121, 242, 0xffffffff, 581, 18, 19, 18,
    1001, 66, 91
  ]);
  return {
    cameras,
    observations,
    featureIds,
    pairs: new Uint32Array([0, 1, 0, 1, 1, 0, 1, 8, 2, 0, 9, 2]),
    intrinsics: new Float32Array(cameras.flatMap(camera => camera.intrinsics)),
    extrinsics: new Float32Array(cameras.flatMap(camera => camera.extrinsics))
  };
}
