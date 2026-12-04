// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number, number];
export type Triplet = readonly [Point, Point, Point];
export type Quaternion = readonly [number, number, number, number];
export type Matrix = readonly [Point, Point, Point];

const ZERO: Point = [0, 0, 0];
const AXES: Matrix = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
];
const COVARIANCE_INDICES = [
  [0, 0],
  [0, 1],
  [0, 2],
  [1, 1],
  [1, 2],
  [2, 2]
] as const;

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function subtractPackedPoints(first: Point, second: Point): Point {
  return [
    Math.fround(first[0] - second[0]),
    Math.fround(first[1] - second[1]),
    Math.fround(first[2] - second[2])
  ];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function rotate(point: Point, rotation: Quaternion): Point {
  // Evaluate q p q^-1 through vector products in double precision rather than using
  // a shader rotation matrix. The basis vectors are exact unit coordinates.
  const length = Math.hypot(...rotation);
  const scalar = rotation[0] / length;
  const vector: Point = [rotation[1] / length, rotation[2] / length, rotation[3] / length];
  const first = cross(vector, point);
  const second = cross(vector, first);
  return [
    point[0] + 2 * (scalar * first[0] + second[0]),
    point[1] + 2 * (scalar * first[1] + second[1]),
    point[2] + 2 * (scalar * first[2] + second[2])
  ];
}

function classifyTripletOnCPU(points: Triplet) {
  const [centre, first, second] = points;
  if (points.some(point => point.some(value => !Number.isFinite(value)))) {
    return {kind: 'invalid'} as const;
  }
  const firstEdge = subtractPackedPoints(first, centre);
  const secondEdge = subtractPackedPoints(second, centre);
  const edges = [firstEdge, secondEdge];
  if (edges.some(edge => edge.some(value => !Number.isFinite(value)))) {
    return {kind: 'invalid'} as const;
  }
  const [firstLength, secondLength] = edges.map(edge => Math.hypot(...edge));
  if (firstLength === 0 || secondLength === 0) {
    return {kind: 'degenerate'} as const;
  }
  if (
    edges.some(edge => {
      const largest = Math.max(...edge.map(Math.abs));
      return largest < 2 ** -63 || largest > 2 ** 63;
    })
  ) {
    return {kind: 'invalid'} as const;
  }
  const winding = cross(firstEdge, secondEdge);
  const windingLength = Math.hypot(...winding);
  if (windingLength / firstLength / secondLength <= 2 ** -12) {
    return {kind: 'degenerate'} as const;
  }
  const unit = 1 / windingLength;
  const normal: Point = [winding[0] * unit, winding[1] * unit, winding[2] * unit];
  return {kind: 'usable', firstEdge, secondEdge, normal} as const;
}

function isPackedCovarianceUsable(covariance: Float32Array): boolean {
  if (!covariance.every(Number.isFinite)) return false;
  // Express each packed entry as an exact signed multiple of 2^-149, then use BigInt
  // principal minors independently of the GPU's finite-width aligned sums.
  const [xx, xy, xz, yy, yz, zz] = Array.from(new Uint32Array(covariance.buffer), word => {
    const exponent = (word >>> 23) & 0xff;
    const significand = (word & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
    const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
    return word >>> 31 ? -magnitude : magnitude;
  });
  const minors = [xx * yy - xy * xy, xx * zz - xz * xz, yy * zz - yz * yz];
  const determinant = xx * yy * zz + 2n * xy * xz * yz - xx * yz * yz - yy * xz * xz - zz * xy * xy;
  return (
    [xx, yy, zz, ...minors, determinant].every(value => value >= 0n) &&
    minors.some(value => value > 0n)
  );
}

/** Classifies float32 point differences and checks the covariance after packing. */
export function reconstructTripletOnCPU(points: Triplet, included = true) {
  const empty = {
    centre: ZERO,
    normal: ZERO,
    covariance: [0, 0, 0, 0, 0, 0],
    validity: 0,
    degenerate: 0,
    invalid: 0
  };
  if (!included) return empty;
  const centre = points[0];
  const plane = classifyTripletOnCPU(points);
  if (plane.kind === 'invalid') return {...empty, invalid: 1};
  if (plane.kind === 'degenerate') return {...empty, centre, degenerate: 1};
  const {firstEdge, secondEdge, normal} = plane;
  // Evaluate the Gram–Schmidt subtraction directly in float64. The shader uses a double cross.
  const projection = dot(firstEdge, secondEdge) / dot(firstEdge, firstEdge);
  const perpendicular: Point = [
    secondEdge[0] - projection * firstEdge[0],
    secondEdge[1] - projection * firstEdge[1],
    secondEdge[2] - projection * firstEdge[2]
  ];
  const covariance = Float32Array.from(
    COVARIANCE_INDICES,
    ([row, column]) =>
      firstEdge[row] * firstEdge[column] + perpendicular[row] * perpendicular[column]
  );
  if (!isPackedCovarianceUsable(covariance)) return {...empty, invalid: 1};
  return {...empty, centre, covariance: Array.from(covariance), normal, validity: 1};
}

/** Independent quaternion/point oracle, rounded once to the packed vertex representation. */
export function encodeTripletOnCPU(
  centre: Point,
  scales: Point,
  rotation: Quaternion,
  included = true
) {
  const empty = {points: [ZERO, ZERO, ZERO] as Triplet, validity: 0, invalid: Number(included)};
  if (
    !included ||
    ![...centre, ...scales, ...rotation].every(Number.isFinite) ||
    scales.some(scale => scale < 0) ||
    Math.hypot(...rotation) === 0
  ) {
    return empty;
  }
  const shortest = scales.indexOf(Math.min(...scales));
  function endpoint(axis: number): Point {
    const direction = rotate(AXES[axis], rotation);
    return [
      Math.fround(centre[0] + scales[axis] * direction[0]),
      Math.fround(centre[1] + scales[axis] * direction[1]),
      Math.fround(centre[2] + scales[axis] * direction[2])
    ];
  }
  const points: Triplet = [centre, endpoint((shortest + 1) % 3), endpoint((shortest + 2) % 3)];
  return classifyTripletOnCPU(points).kind === 'usable' ? {points, validity: 1, invalid: 0} : empty;
}

export function deformTriplet(points: Triplet, linear: Matrix, translation: Point): Triplet {
  function transform(point: Point): Point {
    return [
      Math.fround(dot(linear[0], point) + translation[0]),
      Math.fround(dot(linear[1], point) + translation[1]),
      Math.fround(dot(linear[2], point) + translation[2])
    ];
  }
  return [transform(points[0]), transform(points[1]), transform(points[2])];
}

/** Computes R Σ R^T for a rigid or reflected orthogonal map, independently of the triplets. */
export function transformOrthogonalCovarianceOnCPU(covariance: Matrix, linear: Matrix): number[] {
  return COVARIANCE_INDICES.map(([row, column]) => {
    const covarianceTimesAxis: Point = [
      dot(covariance[0], linear[column]),
      dot(covariance[1], linear[column]),
      dot(covariance[2], linear[column])
    ];
    return dot(linear[row], covarianceTimesAxis);
  });
}
