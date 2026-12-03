// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Vector3 = readonly [number, number, number];
export type Quaternion = readonly [number, number, number, number];
export type Ellipsoid = {position: Vector3; radii: Vector3; rotation: Quaternion};
export type SplatEllipsoid = Ellipsoid & {opacity?: number; mask?: number};
type Matrix = readonly [Vector3, Vector3, Vector3];
export const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const MAXIMUM_COLLISION_COUNT = 262_144;
const IDENTITY_ROTATION: Quaternion = [1, 0, 0, 0];
const AXES: Matrix = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
];

export function ellipsoid(
  position: Vector3,
  radii: Vector3,
  rotation: Quaternion = IDENTITY_ROTATION
): Ellipsoid {
  return {position, radii, rotation};
}

export function axisRotation(axis: Vector3, angle: number): Quaternion {
  const scale = Math.sin(angle / 2) / Math.hypot(...axis);
  return [Math.cos(angle / 2), axis[0] * scale, axis[1] * scale, axis[2] * scale];
}

export function addScaled(base: Vector3, direction: Vector3, scale: number): Vector3 {
  return [
    base[0] + scale * direction[0],
    base[1] + scale * direction[1],
    base[2] + scale * direction[2]
  ];
}

function dot(first: Vector3, second: Vector3): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Vector3, second: Vector3): Vector3 {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function rotate(vector: Vector3, rotation: Quaternion): Vector3 {
  const [scalar, first, second, third] = rotation;
  const norm = Math.hypot(...rotation);
  const imaginary: Vector3 = [first / norm, second / norm, third / norm];
  const perpendicular = cross(imaginary, vector);
  return addScaled(
    addScaled(vector, perpendicular, (2 * scalar) / norm),
    cross(imaginary, perpendicular),
    2
  );
}

function getAxes(rotation: Quaternion): Matrix {
  return [rotate(AXES[0], rotation), rotate(AXES[1], rotation), rotate(AXES[2], rotation)];
}

function applyShape(shape: Ellipsoid, vector: Vector3): Vector3 {
  return getAxes(shape.rotation).reduce<Vector3>(
    (result, axis, index) => addScaled(result, axis, dot(axis, vector) * shape.radii[index] ** 2),
    [0, 0, 0]
  );
}

/** Support point relative to the centre, independent of the contact minimization. */
export function supportOffset(shape: Ellipsoid, direction: Vector3): Vector3 {
  const numerator = applyShape(shape, direction);
  return addScaled([0, 0, 0], numerator, 1 / Math.sqrt(dot(direction, numerator)));
}

export function normalizedSquaredDistance(shape: Ellipsoid, point: Vector3): number {
  const delta = addScaled(point, shape.position, -1);
  return getAxes(shape.rotation).reduce(
    (sum, axis, index) => sum + (dot(axis, delta) / shape.radii[index]) ** 2,
    0
  );
}

// Independent evaluator: solve the mixed covariance system by partial-pivot Gaussian elimination.
function solveWeightedCovariance(first: Matrix, second: Matrix, weight: number, delta: Vector3) {
  const matrix = first.map((row, index) => [
    ...row.map((entry, column) => (1 - weight) * entry + weight * second[index][column]),
    delta[index]
  ]);
  for (let column = 0; column < 3; column++) {
    let pivot = column;
    for (let row = column + 1; row < 3; row++) {
      if (Math.abs(matrix[row][column]) > Math.abs(matrix[pivot][column])) pivot = row;
    }
    [matrix[column], matrix[pivot]] = [matrix[pivot], matrix[column]];
    for (let row = column + 1; row < 3; row++) {
      const multiplier = matrix[row][column] / matrix[column][column];
      for (let entry = column + 1; entry < 4; entry++) {
        matrix[row][entry] -= multiplier * matrix[column][entry];
      }
    }
  }
  const solution: [number, number, number] = [0, 0, 0];
  for (let row = 2; row >= 0; row--) {
    let residual = matrix[row][3];
    for (let column = row + 1; column < 3; column++) {
      residual -= matrix[row][column] * solution[column];
    }
    solution[row] = residual / matrix[row][row];
  }
  return solution;
}

/** Float64 direct-solve reference, using ternary search over the same exact condition. */
export function getPairScore(first: Ellipsoid, second: Ellipsoid): number {
  const firstMatrix: Matrix = [
    applyShape(first, AXES[0]),
    applyShape(first, AXES[1]),
    applyShape(first, AXES[2])
  ];
  const secondMatrix: Matrix = [
    applyShape(second, AXES[0]),
    applyShape(second, AXES[1]),
    applyShape(second, AXES[2])
  ];
  const delta = addScaled(second.position, first.position, -1);
  const evaluate = (weight: number) =>
    weight *
    (1 - weight) *
    dot(delta, solveWeightedCovariance(firstMatrix, secondMatrix, weight, delta));
  let lower = 0;
  let upper = 1;
  for (let iteration = 0; iteration < 80; iteration++) {
    const firstWeight = lower + (upper - lower) / 3;
    const secondWeight = upper - (upper - lower) / 3;
    if (evaluate(firstWeight) < evaluate(secondWeight)) lower = firstWeight;
    else upper = secondWeight;
  }
  return evaluate((lower + upper) * 0.5);
}

export function getPairMargin(first: Ellipsoid, second: Ellipsoid): number {
  return getPairScore(first, second) - 1;
}

export function roundEllipsoid(shape: Ellipsoid): Ellipsoid {
  const [east, north, up] = shape.position.map(Math.fround);
  const [firstRadius, secondRadius, thirdRadius] = shape.radii.map(Math.fround);
  const [scalar, firstRotation, secondRotation, thirdRotation] = shape.rotation.map(Math.fround);
  return {
    position: [east, north, up],
    radii: [firstRadius, secondRadius, thirdRadius],
    rotation: [scalar, firstRotation, secondRotation, thirdRotation]
  };
}

function isValid(shape: Ellipsoid): boolean {
  return (
    shape.position.every(Number.isFinite) &&
    shape.radii.every(radius => Number.isFinite(radius) && radius > 0) &&
    shape.rotation.every(Number.isFinite) &&
    shape.rotation.some(component => component !== 0)
  );
}

export function referenceBatch(
  queries: readonly Ellipsoid[],
  splats: readonly SplatEllipsoid[],
  sigmaLevel: number,
  maximumCollisionCount: number,
  tolerance: number
) {
  const sigma = Math.fround(sigmaLevel);
  const capValid =
    Number.isInteger(maximumCollisionCount) &&
    maximumCollisionCount >= 0 &&
    maximumCollisionCount <= MAXIMUM_COLLISION_COUNT;
  const parametersValid = Number.isFinite(sigma) && sigma >= MINIMUM_NORMAL_FLOAT32 && capValid;
  let invalidCount = 0;
  let unresolvedCount = 0;
  let overflow = 0;
  const eligible: Ellipsoid[] = [];
  for (const splat of splats) {
    if (splat.mask === 0) continue;
    const rounded = roundEllipsoid(splat);
    const opacity = Math.fround(splat.opacity ?? 1);
    if (!isValid(rounded) || !(opacity >= 0 && opacity <= 1)) {
      invalidCount++;
      continue;
    }
    const [first, second, third] = rounded.radii.map(radius => radius * sigma);
    eligible.push({...rounded, radii: [first, second, third]});
  }
  const rows = queries.map(input => {
    const query = roundEllipsoid(input);
    if (!isValid(query)) {
      invalidCount++;
      return {collides: 0, collisionCount: 0, nearestMargin: NaN, validity: 0};
    }
    let validity = Number(parametersValid);
    let nearestMargin = Infinity;
    let count = 0;
    for (const splat of eligible) {
      const radii = [...query.radii, ...splat.radii];
      const maximumRadius = Math.max(...radii);
      const minimumRadius = Math.min(...radii);
      const radiiSupported =
        minimumRadius >= MINIMUM_NORMAL_FLOAT32 &&
        maximumRadius <= MAXIMUM_FLOAT32 &&
        minimumRadius >= maximumRadius * 2 ** -16;
      const score = parametersValid && radiiSupported ? getPairScore(query, splat) : NaN;
      // Float64 carries wide or subnormal centre differences directly. The GPU keeps those
      // differences scaled. Both routes reject unsupported effective radii and scores.
      const contactDistance = Math.sqrt(score);
      const displacement = Math.hypot(...addScaled(splat.position, query.position, -1));
      const decisionGuard = 2 ** -22 * (displacement / minimumRadius) + 2 ** -20 * contactDistance;
      // In the closed-form sphere route the solver also allows a relative error of 2^-18
      // on the score before taking its square root. Test certification in distance units.
      const spheres =
        query.radii.every(radius => radius === query.radii[0]) &&
        splat.radii.every(radius => radius === splat.radii[0]);
      const relativeScoreGuard = spheres ? 2 ** -18 : 0;
      const lowerDistance = contactDistance * Math.sqrt(1 - relativeScoreGuard) - decisionGuard;
      const upperDistance = contactDistance * Math.sqrt(1 + relativeScoreGuard) + decisionGuard;
      const thresholdDistance = Math.sqrt(1 + tolerance);
      if (
        !(score <= MAXIMUM_FLOAT32) ||
        (thresholdDistance >= lowerDistance && thresholdDistance <= upperDistance)
      ) {
        validity = 0;
        unresolvedCount++;
        continue;
      }
      const margin = score - 1;
      nearestMargin = Math.min(nearestMargin, margin);
      if (margin <= tolerance) count++;
    }
    if (capValid && count > maximumCollisionCount) overflow = 1;
    return {
      collides: Number(count > 0),
      collisionCount: capValid ? Math.min(count, maximumCollisionCount) : 0,
      nearestMargin: validity ? nearestMargin : NaN,
      validity
    };
  });
  return {rows, invalidCount, unresolvedCount, overflow};
}

/** Identical ellipsoids whose rounded axes can move the polynomial across the threshold. */
export function separatedThinCollisionPair() {
  const radii: Vector3 = [65536, 65536, 1];
  const rotation: Quaternion = [1, 6, 5, 5];
  return {
    query: ellipsoid([0, 0, 0], radii, rotation),
    splat: ellipsoid([1.609316110610962, 0.8736287355422974, -0.804658055305481], radii, rotation)
  };
}

/** Fixed float32 inputs from the precision review and two range boundaries. */
export function collisionPrecisionCases() {
  const thinRadii: Vector3 = [125, 125 / 65536, 125];
  const thinRotation: Quaternion = [3, 0, 0, 4];
  const normalFloor = 2 ** -126;
  const wide = 2 ** 127;
  const smallestSphere: Vector3 = [normalFloor, normalFloor, normalFloor];
  const subnormalSphere: Vector3 = [0.5 * normalFloor, 0.5 * normalFloor, 0.5 * normalFloor];
  const largestSphere: Vector3 = [wide, wide, wide];
  const unit: Vector3 = [1, 1, 1];
  return [
    {
      id: 'thin-displacement',
      sigmaLevel: 1,
      splats: [ellipsoid([-42 - 192 / 65536, 144 - 56 / 65536, 0], thinRadii, thinRotation)],
      queries: [
        ellipsoid([0, 2 ** -18, 0], thinRadii, thinRotation),
        ellipsoid([0, -(2 ** -18), 0], thinRadii, thinRotation)
      ],
      flags: [0, 0],
      validity: [0, 0],
      unresolvedCount: 2,
      margins: [NaN, NaN]
    },
    {
      id: 'subnormal-centre',
      sigmaLevel: 1,
      splats: [ellipsoid([2.5 * normalFloor, 0, 0], smallestSphere)],
      queries: [ellipsoid([0.75 * normalFloor, 0, 0], smallestSphere)],
      flags: [1],
      validity: [1],
      unresolvedCount: 0,
      margins: [-0.234375]
    },
    {
      id: 'wide-displacement',
      sigmaLevel: 1,
      splats: [ellipsoid([wide, 0, 0], largestSphere)],
      queries: [ellipsoid([-wide, 0, 0], largestSphere)],
      flags: [1],
      validity: [1],
      unresolvedCount: 0,
      margins: [0]
    },
    {
      id: 'effective-radius-overflow',
      sigmaLevel: 4,
      splats: [ellipsoid([0, 0, 0], largestSphere)],
      queries: [ellipsoid([0, 0, 0], largestSphere)],
      flags: [0],
      validity: [0],
      unresolvedCount: 1,
      margins: [NaN]
    },
    {
      id: 'contact-score-overflow',
      sigmaLevel: 1,
      splats: [ellipsoid([2 ** 65, 0, 0], unit)],
      queries: [ellipsoid([0, 0, 0], unit)],
      flags: [0],
      validity: [0],
      unresolvedCount: 1,
      margins: [NaN]
    },
    {
      id: 'subnormal-scene-scale',
      sigmaLevel: 2,
      splats: [ellipsoid([1.75 * normalFloor, 0, 0], subnormalSphere)],
      queries: [ellipsoid([0, 0, 0], smallestSphere)],
      flags: [1],
      validity: [1],
      unresolvedCount: 0,
      margins: [-0.234375]
    }
  ];
}
