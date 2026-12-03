// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type CloudPoint = readonly [number, number, number];

export const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
export const TRIMMED_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1];
// Rotate (x,y,z) to (-y,x,z), then add (30,-12,8).
export const GLOBAL_POSE = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 30, -12, 8, 1];
export const TRIMMED_SOURCE: readonly CloudPoint[] = [
  [0, 0, 0],
  [18, 16, 0],
  [5, 0, 0],
  [-16, -10, 2],
  [0, 7, 0],
  [3, -18, -2]
];
export const TRIMMED_TARGET: readonly CloudPoint[] = [
  [0, 7, 1],
  [5, 0, 1],
  [0, 0, 1],
  [21, 16, 0],
  [-16, -7, 2],
  [3, -18, 2]
];
export const GLOBAL_SOURCE: readonly [CloudPoint, CloudPoint, CloudPoint, CloudPoint] = [
  [0, 0, 0],
  [4, 0, 0],
  [0, 6, 0],
  [1, 2, 3]
];
export const TRIM_CHECKPOINT_SOURCE: readonly CloudPoint[] = [
  [0, 0, 0],
  [12, 0, 0],
  [0, 12, 0],
  [4, 4, 0],
  [20, 20, 0]
];

export function applyOraclePose(transform: readonly number[], point: CloudPoint): CloudPoint {
  const applyAxis = (axis: number) =>
    transform[axis] * point[0] +
    transform[axis + 4] * point[1] +
    transform[axis + 8] * point[2] +
    transform[axis + 12];
  return [applyAxis(0), applyAxis(1), applyAxis(2)];
}

function squaredDistance(first: CloudPoint, second: CloudPoint): number {
  return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2 + (first[2] - second[2]) ** 2;
}

/** Float64 nearest-pair enumeration followed by a separate float32 ranking key. */
export function getOracleTrimmedPairs(
  source: readonly CloudPoint[],
  target: readonly CloudPoint[],
  transform: readonly number[],
  maximumDistance: number,
  overlapRatio: number
) {
  const accepted = source.flatMap((point, row) => {
    const position = applyOraclePose(transform, point);
    let nearest: CloudPoint | undefined;
    let bestDistance = Infinity;
    for (const reference of target) {
      const distance = squaredDistance(position, reference);
      if (distance <= maximumDistance ** 2 && distance < bestDistance) {
        nearest = reference;
        bestDistance = distance;
      }
    }
    if (!nearest) return [];
    const difference = nearest.map((value, axis) =>
      Math.fround(Math.fround(value) - Math.fround(position[axis]))
    );
    const key = Math.fround(difference.reduce((sum, coordinate) => sum + coordinate ** 2, 0));
    return [{row, distance: bestDistance, key}];
  });
  const requiredCount = Math.ceil(source.length * overlapRatio);
  const retained = accepted
    .sort((first, second) => first.key - second.key || first.row - second.row)
    .slice(0, requiredCount);
  const mask = source.map((_point, row) => Number(retained.some(pair => pair.row === row)));
  const sum = retained.reduce((value, pair) => value + pair.distance, 0);
  return {
    mask,
    count: retained.length,
    requiredCount,
    residual: retained.length ? Math.sqrt(sum / retained.length) : 0
  };
}

function subtract(first: CloudPoint, second: CloudPoint): CloudPoint {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function cross(first: CloudPoint, second: CloudPoint): CloudPoint {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function normalize(point: CloudPoint, length: number): CloudPoint {
  return [point[0] / length, point[1] / length, point[2] / length];
}

function getTriangleFrame(points: readonly [CloudPoint, CloudPoint, CloudPoint]) {
  const along = subtract(points[1], points[0]);
  const normal = cross(along, subtract(points[2], points[0]));
  const alongLength = Math.hypot(...along);
  const normalLength = Math.hypot(...normal);
  if (alongLength === 0 || normalLength === 0) return undefined;
  const first = normalize(along, alongLength);
  const third = normalize(normal, normalLength);
  return [first, cross(third, first), third];
}

/**
 * Exact fixture oracle. Build a proper frame from each ordered triangle and test all four
 * correspondences in float64. The GPU fits candidates with a quaternion eigensolve instead.
 */
export function findOracleFourPointPose(
  source: readonly [CloudPoint, CloudPoint, CloudPoint, CloudPoint],
  target: readonly CloudPoint[]
): number[] | undefined {
  const sourceAxes = getTriangleFrame([source[0], source[1], source[2]]);
  if (!sourceAxes) return undefined;
  for (const [firstRow, first] of target.entries()) {
    for (const [secondRow, second] of target.entries()) {
      if (firstRow === secondRow) continue;
      for (const [thirdRow, third] of target.entries()) {
        if (thirdRow === firstRow || thirdRow === secondRow) continue;
        const targetAxes = getTriangleFrame([first, second, third]);
        if (!targetAxes) continue;
        const transform = [0, 1, 2].flatMap(column => [
          ...[0, 1, 2].map(row =>
            sourceAxes.reduce((sum, axis, index) => sum + axis[column] * targetAxes[index][row], 0)
          ),
          0
        ]);
        transform.push(0, 0, 0, 1);
        const translation = subtract(first, applyOraclePose(transform, source[0]));
        transform.splice(12, 3, ...translation);
        if (
          squaredDistance(applyOraclePose(transform, source[1]), second) > 1e-18 ||
          squaredDistance(applyOraclePose(transform, source[2]), third) > 1e-18
        ) {
          continue;
        }
        const movedFourth = applyOraclePose(transform, source[3]);
        if (
          target.some(
            (point, row) =>
              row !== firstRow &&
              row !== secondRow &&
              row !== thirdRow &&
              squaredDistance(movedFourth, point) <= 1e-18
          )
        ) {
          return transform;
        }
      }
    }
  }
  return undefined;
}

export function getFourPointFixtureTarget(): CloudPoint[] {
  const moved = GLOBAL_SOURCE.map(point => applyOraclePose(GLOBAL_POSE, point));
  return [moved[2], [110, 40, -25], moved[0], moved[3], moved[1]];
}
