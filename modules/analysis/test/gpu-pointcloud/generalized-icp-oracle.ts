// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number, number];
type Matrix = readonly Point[];
export type Covariance = readonly [number, number, number, number, number, number];
export type Robust = {method: 'huber' | 'tukey'; scale: number};

export const ISOTROPIC_COVARIANCE: Covariance = [0.5, 0, 0, 0.5, 0, 0.5];
export const AXIS_POINTS: readonly Point[] = [
  [5, 0, 0],
  [-5, 0, 0],
  [0, 5, 0],
  [0, -5, 0],
  [0, 0, 5],
  [0, 0, -5]
];

export function makePose(angle = 0, translation: Point = [0, 0, 0]): number[] {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle) || 0;
  return [cosine, sine, 0, 0, -sine || 0, cosine, 0, 0, 0, 0, 1, 0, ...translation, 1];
}

export function transformPoint(point: Point, pose: ArrayLike<number>): Point {
  return [
    pose[0] * point[0] + pose[4] * point[1] + pose[8] * point[2] + pose[12],
    pose[1] * point[0] + pose[5] * point[1] + pose[9] * point[2] + pose[13],
    pose[2] * point[0] + pose[6] * point[1] + pose[10] * point[2] + pose[14]
  ];
}

export function shiftPoints(points: readonly Point[], horizontal: readonly number[]): Point[] {
  return points.map((point, index) => [point[0] + horizontal[index], point[1], point[2]]);
}

function expandCovariance([first, crossXY, crossXZ, second, crossYZ, third]: Covariance): Matrix {
  return [
    [first, crossXY, crossXZ],
    [crossXY, second, crossYZ],
    [crossXZ, crossYZ, third]
  ];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

/** Direct float64 Mahalanobis quadratic using triple products and the adjugate. */
export function evaluateSquaredMahalanobis(
  difference: Point,
  sourceCovariance: Covariance,
  targetCovariance: Covariance,
  pose: ArrayLike<number>
): number {
  const source = expandCovariance(sourceCovariance);
  const target = expandCovariance(targetCovariance);
  const rotation: Matrix = [
    [pose[0], pose[4], pose[8]],
    [pose[1], pose[5], pose[9]],
    [pose[2], pose[6], pose[10]]
  ];
  const combined = rotation.map((row, rowIndex): Point => {
    const product: Point = [dot(source[0], row), dot(source[1], row), dot(source[2], row)];
    return [
      dot(product, rotation[0]) + target[rowIndex][0],
      dot(product, rotation[1]) + target[rowIndex][1],
      dot(product, rotation[2]) + target[rowIndex][2]
    ];
  });
  const firstCofactor = cross(combined[1], combined[2]);
  const secondCofactor = cross(combined[2], combined[0]);
  const thirdCofactor = cross(combined[0], combined[1]);
  const determinant = dot(combined[0], firstCofactor);
  return (
    (dot(difference, firstCofactor) * difference[0] +
      dot(difference, secondCofactor) * difference[1] +
      dot(difference, thirdCofactor) * difference[2]) /
    determinant
  );
}

export type RegistrationFixture = {
  source: readonly Point[];
  target: readonly Point[];
  sourceCovariance: readonly Covariance[];
  targetCovariance: readonly Covariance[];
  maximumDistance: number;
  targetGrid?: {
    origin: Point;
    cellSize: number;
    dimensions: Point;
  };
};

export function evaluateGeneralizedICP(
  fixture: RegistrationFixture,
  pose: ArrayLike<number>,
  robust?: Robust
): {count: number; rmse: number; mask: number[]; objective: number} {
  let sum = 0;
  let weightSum = 0;
  let count = 0;
  let objective = 0;
  const mask = fixture.source.map((point, index) => {
    const moved = transformPoint(point, pose);
    let nearest = -1;
    let squaredDistance = fixture.maximumDistance ** 2;
    for (const [row, candidate] of fixture.target.entries()) {
      const grid = fixture.targetGrid;
      if (
        grid &&
        candidate.some(
          (value, axis) =>
            value < grid.origin[axis] ||
            value >= grid.origin[axis] + grid.cellSize * grid.dimensions[axis]
        )
      )
        continue;
      const difference = subtract(candidate, moved);
      const distance = dot(difference, difference);
      if (distance <= squaredDistance && (nearest < 0 || distance < squaredDistance)) {
        nearest = row;
        squaredDistance = distance;
      }
    }
    if (nearest < 0) return 0;
    const squared = evaluateSquaredMahalanobis(
      subtract(fixture.target[nearest], moved),
      fixture.sourceCovariance[index],
      fixture.targetCovariance[nearest],
      pose
    );
    const distance = Math.sqrt(squared);
    let weight = 1;
    if (robust?.method === 'huber') {
      weight = distance > robust.scale ? robust.scale / distance : 1;
      objective +=
        distance <= robust.scale ? squared : robust.scale * (2 * distance - robust.scale);
    } else if (robust?.method === 'tukey') {
      const remainder = Math.max(0, 1 - squared / robust.scale ** 2);
      weight = remainder ** 2;
      objective += (robust.scale ** 2 / 3) * (1 - remainder ** 3);
    } else {
      objective += squared;
    }
    count += Number(weight > 0);
    sum += weight * squared;
    weightSum += weight;
    return Number(weight > 0);
  });
  return {count, rmse: weightSum > 0 ? Math.sqrt(sum / weightSum) : 0, mask, objective};
}

export function makeCovarianceRotationFixture(): RegistrationFixture {
  return {
    source: AXIS_POINTS,
    target: [[6, 0, 0], [-6, 0, 0], ...AXIS_POINTS.slice(2)],
    sourceCovariance: AXIS_POINTS.map(() => [2, 1, 0, 2, 0, 1]),
    targetCovariance: AXIS_POINTS.map(() => [2, -1, 0, 2, 0, 1]),
    maximumDistance: 2
  };
}

export function makeTranslationFixture(anisotropic: boolean): RegistrationFixture {
  return {
    source: AXIS_POINTS,
    target: shiftPoints(
      AXIS_POINTS,
      anisotropic ? [0.1, 0.1, 0.1, 0.1, -0.8, -0.8] : [0.125, 0.125, 0.125, 0.125, 1.125, 1.125]
    ),
    sourceCovariance: AXIS_POINTS.map((_, index) =>
      anisotropic && index >= 4 ? [6, 0, 0, 0.5, 0, 0.5] : ISOTROPIC_COVARIANCE
    ),
    targetCovariance: AXIS_POINTS.map((_, index) =>
      anisotropic && index >= 4 ? [4, 0, 0, 0.5, 0, 0.5] : ISOTROPIC_COVARIANCE
    ),
    maximumDistance: 2
  };
}
