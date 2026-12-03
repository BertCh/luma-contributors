// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';

type Point = readonly [number, number];
type Polygon = readonly (readonly Point[])[];
export type Multipolygon = readonly Polygon[];

function normalDensity(value: number): number {
  return Math.exp(-0.5 * value * value) / Math.sqrt(2 * Math.PI);
}

function integrate(
  lower: number,
  upper: number,
  integrand: (value: number) => number,
  steps: number
): number {
  if (upper <= lower) return 0;
  const step = (upper - lower) / steps;
  let sum = integrand(lower) + integrand(upper);
  for (let index = 1; index < steps; index++) {
    sum += (index % 2 === 0 ? 2 : 4) * integrand(lower + index * step);
  }
  return (sum * step) / 3;
}

/** Independent float64 Gaussian mass via composite Simpson integration of the density. */
export function normalMass(lower: number, upper: number): number {
  const start = Math.max(-38, lower);
  const end = Math.min(38, upper);
  const steps = 2 * Math.max(256, Math.ceil(32 * (end - start)));
  return integrate(start, end, normalDensity, steps);
}

function integrateAxialMass(
  lower: number,
  upper: number,
  massAcross: (axial: number) => number
): number {
  lower = Math.max(-38, lower);
  upper = Math.min(38, upper);
  if (upper <= lower) return 0;
  const midpoint = (lower + upper) / 2;
  const halfWidth = (upper - lower) / 2;
  // The sine substitution removes endpoint square roots at disk/capsule tips.
  return integrate(
    -Math.PI / 2,
    Math.PI / 2,
    angle => {
      const axial = midpoint + halfWidth * Math.sin(angle);
      return halfWidth * Math.cos(angle) * normalDensity(axial) * massAcross(axial);
    },
    512
  );
}

/** Float64 disk mass by conditioning along the separation axis. */
export function distanceProbability(
  first: Point,
  second: Point,
  firstSigma: number,
  secondSigma: number,
  radius: number
): number {
  const separation = Math.hypot(first[0] - second[0], first[1] - second[1]);
  const sigma = Math.hypot(firstSigma, secondSigma);
  if (sigma === 0) return Number(separation <= radius);
  if (separation === 0) return -Math.expm1(-0.5 * (radius / sigma) ** 2);
  const leftTip = (-radius - separation) / sigma;
  const rightTip = (radius - separation) / sigma;
  return integrateAxialMass(leftTip, rightTip, axial => {
    const halfChord = Math.sqrt(Math.max(0, (rightTip - axial) * (axial - leftTip)));
    return normalMass(-halfChord, halfChord);
  });
}

export function halfPlaneProbability(
  point: Point,
  start: Point,
  end: Point,
  sigma: number
): number {
  const directionX = end[0] - start[0];
  const directionY = end[1] - start[1];
  const length = Math.hypot(directionX, directionY);
  if (length === 0) return NaN;
  const signed = (directionX * (point[1] - start[1]) - directionY * (point[0] - start[0])) / length;
  return sigma === 0 ? Number(signed >= 0) : normalMass(-signed / sigma, Infinity);
}

/** Float64 integration of the true capsule, including its two semicircular ends. */
export function segmentBufferProbability(
  point: Point,
  start: Point,
  end: Point,
  sigma: number,
  radius: number
): number {
  const directionX = end[0] - start[0];
  const directionY = end[1] - start[1];
  const length = Math.hypot(directionX, directionY);
  if (length === 0) return distanceProbability(point, start, sigma, 0, radius);

  const deltaX = point[0] - start[0];
  const deltaY = point[1] - start[1];
  const along = (directionX * deltaX + directionY * deltaY) / length;
  const across = (directionX * deltaY - directionY * deltaX) / length;
  if (sigma === 0) {
    return Number(Math.hypot(across, along - Math.max(0, Math.min(length, along))) <= radius);
  }
  const startCut = -along / sigma;
  const endCut = (length - along) / sigma;
  const height = radius / sigma;
  const shiftedAcross = across / sigma;
  const acrossMass = (halfHeight: number) =>
    normalMass(-halfHeight - shiftedAcross, halfHeight - shiftedAcross);
  const capMass = (distanceFromEnd: number) =>
    acrossMass(Math.sqrt(Math.max(0, height ** 2 - distanceFromEnd ** 2)));
  return (
    normalMass(startCut, endCut) * acrossMass(height) +
    integrateAxialMass(startCut - height, startCut, axial => capMass(axial - startCut)) +
    integrateAxialMass(endCut, endCut + height, axial => capMass(axial - endCut))
  );
}

function classifyRing(point: Point, ring: readonly Point[]): 'boundary' | 'inside' | 'outside' {
  let inside = false;
  for (let index = 0; index < ring.length; index++) {
    const [startX, startY] = ring[index];
    const [endX, endY] = ring[(index + 1) % ring.length];
    const [pointX, pointY] = point;
    const cross = (endX - startX) * (pointY - startY) - (endY - startY) * (pointX - startX);
    if (
      cross === 0 &&
      pointX >= Math.min(startX, endX) &&
      pointX <= Math.max(startX, endX) &&
      pointY >= Math.min(startY, endY) &&
      pointY <= Math.max(startY, endY)
    ) {
      return 'boundary';
    }
    if (startY > pointY !== endY > pointY) {
      const crossing = startX + ((endX - startX) * (pointY - startY)) / (endY - startY);
      if (crossing > pointX) inside = !inside;
    }
  }
  return inside ? 'inside' : 'outside';
}

export function containsPoint(point: Point, geometry: Multipolygon): boolean {
  return geometry.some(polygon => {
    let inside = false;
    for (const ring of polygon) {
      const classification = classifyRing(point, ring);
      if (classification === 'boundary') return true;
      if (classification === 'inside') inside = !inside;
    }
    return inside;
  });
}

export function rectangle(
  minimumX: number,
  minimumY: number,
  maximumX: number,
  maximumY: number
): readonly Point[] {
  return [
    [minimumX, minimumY],
    [maximumX, minimumY],
    [maximumX, maximumY],
    [minimumX, maximumY]
  ];
}

/** Exact counter addresses, followed by a separate float64 ray-crossing oracle. */
export function sampledProbability(options: {
  mean: Point;
  sigma: number;
  pair: number;
  sampleCount: number;
  seed: number;
  scenario: number;
  polygon: Multipolygon;
  intersection?: Multipolygon;
}): number {
  const {mean, sigma, pair, sampleCount, seed, scenario, polygon, intersection} = options;
  const matches = (point: Point) =>
    containsPoint(point, polygon) && (!intersection || containsPoint(point, intersection));
  if (sigma === 0) return Number(matches(mean));
  let hits = 0;
  for (let step = 0; step < sampleCount; step++) {
    const key = {seed, scenario, cell: pair, step};
    const normalX = getCounterRandomSample({...key, draw: 0}).normal;
    const normalY = getCounterRandomSample({...key, draw: 1}).normal;
    const point: Point = [mean[0] + sigma * normalX, mean[1] + sigma * normalY];
    if (matches(point)) hits++;
  }
  return hits / sampleCount;
}
