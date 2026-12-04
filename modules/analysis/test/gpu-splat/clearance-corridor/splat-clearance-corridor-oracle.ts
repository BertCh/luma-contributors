// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  axisRotation,
  ellipsoid,
  getPairMargin,
  roundEllipsoid,
  type Ellipsoid,
  type SplatEllipsoid,
  type Vector3
} from '../collision-query/splat-collision-reference';

export const MISSING_ROW = 0xffffffff;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const CONTACT_TOLERANCE = 0.0001;

type SphereEvidence = {code: 1 | 2 | 3; obstacleId: number};

export function endpointDistance(first: Vector3, second: Vector3): number {
  return Math.hypot(first[0] - second[0], first[1] - second[1], first[2] - second[2]);
}

export function float32Vector(vector: Vector3): Vector3 {
  return [Math.fround(vector[0]), Math.fround(vector[1]), Math.fround(vector[2])];
}

function getConfidenceEllipsoid(
  source: SplatEllipsoid,
  sigma: number
): Ellipsoid | null | undefined {
  if (source.mask === 0) return undefined;
  const shape = roundEllipsoid(source);
  const opacity = Math.fround(source.opacity ?? 1);
  const shapeValid =
    shape.position.every(Number.isFinite) &&
    shape.radii.every(radius => Number.isFinite(radius) && radius > 0) &&
    shape.rotation.every(Number.isFinite) &&
    shape.rotation.some(value => value !== 0) &&
    opacity >= 0 &&
    opacity <= 1;
  if (!shapeValid) return null;
  const [first, second, third] = shape.radii.map(radius => radius * sigma);
  return {...shape, radii: [first, second, third]};
}

function checkSphere(
  center: Vector3,
  radius: number,
  scene: readonly (Ellipsoid | null | undefined)[]
): SphereEvidence {
  const query = ellipsoid(center, [radius, radius, radius]);
  let firstUnresolved = MISSING_ROW;
  for (const [row, obstacle] of scene.entries()) {
    if (obstacle === undefined) continue;
    const evidence = obstacle ? checkPair(query, obstacle) : 'unresolved';
    if (evidence === 'blocked') return {code: 2, obstacleId: row};
    if (evidence === 'unresolved' && firstUnresolved === MISSING_ROW) firstUnresolved = row;
  }
  return {code: firstUnresolved === MISSING_ROW ? 1 : 3, obstacleId: firstUnresolved};
}

function checkPair(sphere: Ellipsoid, obstacle: Ellipsoid): 'clear' | 'blocked' | 'unresolved' {
  const radii = [sphere.radii[0], ...obstacle.radii];
  const smallest = Math.min(...radii);
  const largest = Math.max(...radii);
  if (
    smallest < MINIMUM_NORMAL_FLOAT32 ||
    largest > MAXIMUM_FLOAT32 ||
    smallest < largest / 65536
  ) {
    return 'unresolved';
  }

  const displacement = endpointDistance(sphere.position, obstacle.position);
  const spheres = obstacle.radii.every(radius => radius === obstacle.radii[0]);
  const score = spheres
    ? (displacement / (sphere.radii[0] + obstacle.radii[0])) ** 2
    : 1 + getPairMargin(sphere, obstacle);
  if (!(score <= MAXIMUM_FLOAT32)) return 'unresolved';

  const contactDistance = Math.sqrt(score);
  const threshold = Math.sqrt(1 + CONTACT_TOLERANCE);
  const centerGuard = (2 ** -22 * displacement) / smallest + 2 ** -20 * contactDistance;
  // Use the sphere predicate's published relative score interval with the independent closed
  // form. Anisotropic fixtures use the direct covariance solve away from the GPU solver's
  // coefficient-dependent uncertainty band.
  const relativeScoreGuard = spheres ? 2 ** -18 : 0;
  const lower = contactDistance * Math.sqrt(1 - relativeScoreGuard) - centerGuard;
  const upper = contactDistance * Math.sqrt(1 + relativeScoreGuard) + centerGuard;
  if (lower > threshold) return 'clear';
  if (upper < threshold) return 'blocked';
  return 'unresolved';
}

/** Check a published sphere using its stored center and full radius, including its padding. */
export function referenceSphere(
  center: Vector3,
  radius: number,
  splats: readonly SplatEllipsoid[],
  sigmaLevel: number
): SphereEvidence {
  return checkSphere(
    center,
    radius,
    splats.map(splat => getConfidenceEllipsoid(splat, Math.fround(sigmaLevel)))
  );
}

/** Exhaustive contact checks on guarded probes built from independent float64 endpoint distances. */
export function referenceCorridor(
  path: readonly Vector3[],
  splats: readonly SplatEllipsoid[],
  {
    sigmaLevel,
    minimumClearance,
    maximumClearance
  }: {
    sigmaLevel: number;
    minimumClearance: number;
    maximumClearance: number;
  }
) {
  const waypoints = path.map(float32Vector);
  const validWaypoints = waypoints.map(point => point.every(value => Math.abs(value) <= 65536));
  const minimum = Math.fround(minimumClearance);
  const maximum = Math.fround(maximumClearance);
  const sigma = Math.fround(sigmaLevel);
  const scene = splats.map(source => getConfidenceEllipsoid(source, sigma));
  const settingsValid =
    sigma >= 1 / 256 &&
    sigma <= 16 &&
    minimum >= 2 ** -14 &&
    maximum >= minimum &&
    maximum <= 65536;
  const levels = [
    minimum,
    (3 * minimum + maximum) / 4,
    (minimum + maximum) / 2,
    (minimum + 3 * maximum) / 4,
    maximum
  ].map(Math.fround);
  const sections = waypoints.slice(1).map((finish, index) => {
    const start = waypoints[index];
    const center = float32Vector([
      (start[0] + finish[0]) / 2,
      (start[1] + finish[1]) / 2,
      (start[2] + finish[2]) / 2
    ]);
    if (!settingsValid || !validWaypoints[index] || !validWaypoints[index + 1]) {
      return {code: 3, obstacleId: MISSING_ROW, center, clearance: NaN, radius: NaN};
    }
    const extent = Math.max(endpointDistance(start, center), endpointDistance(finish, center));
    const tested = levels.map(clearance => {
      // Preserve the geometric minimum for the enclosure assertion. Classify the padded,
      // float32-encoded radius so that padding also participates in the contact range checks.
      const radius = extent + clearance;
      const guardedRadius = Math.fround(
        Math.fround(Math.max(extent, 2 ** -32) + clearance) * (1 + 2 ** -18)
      );
      return {clearance, radius, ...checkSphere(center, guardedRadius, scene)};
    });
    const failedLevel = tested.findIndex(level => level.code !== 1);
    if (failedLevel < 0) return {...tested[4], center};
    const failure = tested[failedLevel];
    const {obstacleId} = failure;
    if (failedLevel === 0) {
      return {code: failure.code, obstacleId, center, clearance: NaN, radius: NaN};
    }
    return {...tested[failedLevel - 1], center, code: failure.code === 2 ? 4 : 5, obstacleId};
  });
  const firstStop = sections.findIndex(section => section.code === 2 || section.code === 3);
  return {
    sections,
    count: firstStop < 0 ? sections.length : firstStop,
    complete: Number(firstStop < 0),
    firstStop: firstStop < 0 ? MISSING_ROW : firstStop,
    invalidCount:
      validWaypoints.filter(valid => !valid).length + scene.filter(row => row === null).length,
    unresolvedCount: sections.filter(section => section.code === 3).length
  };
}

export const STRAIGHT_PATH: readonly Vector3[] = [
  [0, 0, 0],
  [2, 0, 0],
  [4, 0, 0],
  [6, 0, 0]
];
export const STRAIGHT_SCENE: readonly SplatEllipsoid[] = [
  {...ellipsoid([1, 0, 0], [1, 1, 1]), mask: 0},
  ellipsoid([1, 0, 1.92], [0.26, 0.12, 0.13], axisRotation([0, 1, 0], Math.PI / 2)),
  {...ellipsoid([5, 1.15, 0], [0.125, 0.125, 0.125]), opacity: 0}
];
export const STRAIGHT_SETTINGS = {sigmaLevel: 1, minimumClearance: 0.25, maximumClearance: 1.25};

export const TURNING_PATH: readonly Vector3[] = [
  [0, 0, 0],
  [2, 0, 0],
  [2, 2, 0],
  [2, 2, 2]
];
export const TURNING_SCENE: readonly SplatEllipsoid[] = [
  {...ellipsoid([NaN, 0, 0], [1, 1, 1]), mask: 0},
  ellipsoid([2, 1, 0], [0.125, 0.125, 0.125]),
  {...ellipsoid([2, 1, 0], [0.125, 0.125, 0.125]), mask: 4}
];
export const TURNING_SETTINGS = {sigmaLevel: 1, minimumClearance: 0.25, maximumClearance: 0.5};

export const COINCIDENT_PATH: readonly Vector3[] = [
  [0, 0, 0],
  [0, 0, 0]
];
export const OBLIQUE_PATH: readonly Vector3[] = [
  [0, 0, 0],
  [2, 2, 0]
];
export const QUARTER_METER_SETTINGS = {
  sigmaLevel: 1,
  minimumClearance: 0.25,
  maximumClearance: 0.25
};
export const ROTATED_OBSTACLE = ellipsoid(
  [1, 1, 0],
  [1.2, 0.1, 0.1],
  axisRotation([0, 0, 1], Math.PI / 4)
);
export const RATIO_SETTINGS = {sigmaLevel: 1, minimumClearance: 256, maximumClearance: 256};
export const RATIO_OBSTACLE = ellipsoid([512, 0, 0], [1 / 256, 1 / 256, 1 / 256]);
export const SCORE_SETTINGS = {sigmaLevel: 1, minimumClearance: 1, maximumClearance: 1};
export const SCORE_OBSTACLE = ellipsoid([2 ** 70, 0, 0], [1, 1, 1]);
// For spheres, the threshold distance equals their radius sum times sqrt(1 + tolerance).
// At 0.5 m clearance the tested radius is 0.5 + 2^-19, including its outward guard.
export const UNCERTAIN_OBSTACLE = ellipsoid(
  [(0.5 + 2 ** -19 + 0.125) * Math.sqrt(1 + CONTACT_TOLERANCE), 0, 0],
  [0.125, 0.125, 0.125]
);
