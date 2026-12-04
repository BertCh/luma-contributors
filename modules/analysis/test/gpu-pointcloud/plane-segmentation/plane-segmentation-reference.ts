// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {PLANE_PROPOSAL_DOMAIN} from '../../../src/pointcloud-analysis/plane-segmentation/plane-segmentation-parameters';

export type Point = readonly [number, number, number];
export type Plane = readonly [number, number, number, number];

type ReferenceOptions = {
  distanceThreshold: number;
  mask?: readonly number[];
  normals?: readonly Point[];
  normalStatus?: readonly number[];
  maximumNormalAngleDegrees?: number;
};

type ReferenceResult = {
  coefficients: Plane;
  sourceRows: number[];
  rootMeanSquareError: number;
};

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function maximumComponent(point: Point): number {
  return Math.max(...point.map(Math.abs));
}

function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function referenceNormalsAgree(areaDirection: Point, rowNormal: Point, angle: number): boolean {
  if (angle === 0) {
    return cross(areaDirection, rowNormal).every(component => component === 0);
  }
  return (
    angle === 90 ||
    Math.abs(dot(areaDirection, rowNormal)) /
      Math.hypot(...areaDirection) /
      Math.hypot(...rowNormal) >=
      Math.cos((angle * Math.PI) / 180)
  );
}

function isEligible(points: readonly Point[], row: number, options: ReferenceOptions): boolean {
  const point = points[row];
  const normal = options.normals?.[row];
  return (
    options.mask?.[row] !== 0 &&
    (options.normalStatus?.[row] ?? 0) === 0 &&
    point.every(Number.isFinite) &&
    maximumComponent(point) <= 2 ** 120 &&
    (!normal ||
      (normal.every(Number.isFinite) &&
        maximumComponent(normal) >= 2 ** -60 &&
        maximumComponent(normal) <= 2 ** 120))
  );
}

export function getAbsolutePlaneResidual(
  [normalX, normalY, normalZ, offset]: Plane,
  point: Point
): number {
  return Math.abs(dot([normalX, normalY, normalZ], point) + offset);
}

function fitReferenceTriangleWithDirection(
  first: Point,
  second: Point,
  third: Point
): {coefficients: Plane; areaDirection: Point} | undefined {
  const edgeFromFirst = subtract(second, first);
  const edgeToThird = subtract(third, first);
  const largestEdgeComponent = Math.max(
    maximumComponent(edgeFromFirst),
    maximumComponent(edgeToThird),
    maximumComponent(subtract(third, second))
  );
  const crossProduct = cross(edgeFromFirst, edgeToThird);
  const magnitude = Math.hypot(...crossProduct);
  if (largestEdgeComponent < 2 ** -60 || magnitude <= 1e-6 * largestEdgeComponent ** 2) {
    return undefined;
  }
  const firstLargestComponent = crossProduct.find(
    component => Math.abs(component) === maximumComponent(crossProduct)
  )!;
  const signedMagnitude = firstLargestComponent < 0 ? -magnitude : magnitude;
  const normal: Point = [
    crossProduct[0] / signedMagnitude,
    crossProduct[1] / signedMagnitude,
    crossProduct[2] / signedMagnitude
  ];
  return {coefficients: [...normal, -dot(normal, first)], areaDirection: crossProduct};
}

export function fitReferenceTriangle(first: Point, second: Point, third: Point): Plane | undefined {
  return fitReferenceTriangleWithDirection(first, second, third)?.coefficients;
}

/** Binary64 oracle over all distinct unordered triples. Used only for small unique-row fixtures. */
export function fitExhaustivePlane(
  points: readonly Point[],
  options: ReferenceOptions
): ReferenceResult | undefined {
  const rows = points.flatMap((_, row) => (isEligible(points, row, options) ? [row] : []));
  const angle = options.maximumNormalAngleDegrees ?? 30;
  let best: ReferenceResult | undefined;
  for (let first = 0; first < rows.length - 2; first++) {
    for (let second = first + 1; second < rows.length - 1; second++) {
      for (let third = second + 1; third < rows.length; third++) {
        const fit = fitReferenceTriangleWithDirection(
          points[rows[first]],
          points[rows[second]],
          points[rows[third]]
        );
        if (!fit) continue;
        const {coefficients, areaDirection} = fit;
        const sourceRows: number[] = [];
        let squaredErrorSum = 0;
        for (const row of rows) {
          const residual = getAbsolutePlaneResidual(coefficients, points[row]);
          if (residual > options.distanceThreshold) continue;
          const rowNormal = options.normals?.[row];
          if (rowNormal && !referenceNormalsAgree(areaDirection, rowNormal, angle)) continue;
          sourceRows.push(row);
          squaredErrorSum += residual ** 2;
        }
        if (sourceRows.length < 3) continue;
        const rootMeanSquareError = Math.sqrt(squaredErrorSum / sourceRows.length);
        if (
          !best ||
          sourceRows.length > best.sourceRows.length ||
          (sourceRows.length === best.sourceRows.length &&
            rootMeanSquareError < best.rootMeanSquareError)
        ) {
          best = {coefficients, sourceRows, rootMeanSquareError};
        }
      }
    }
  }
  return best;
}

/** Index oracle uses deletion from an explicit list and exact integer multiplication. */
export function drawReferenceTriangle(pointCount: number, seed: number, proposal = 0): number[] {
  const availableRows = Array.from({length: pointCount}, (_, row) => row);
  const selectedRows: number[] = [];
  const words = Array.from({length: 4}, (_, retry) =>
    getPhilox4x32([proposal, 1, retry, PLANE_PROPOSAL_DOMAIN], [seed, pointCount])
  );
  for (let lane = 0; lane < 3; lane++) {
    const bound = BigInt(availableRows.length);
    const domain = 2n ** 32n;
    const product = words
      .map(block => BigInt(block[lane]) * bound)
      .find(candidate => candidate % domain >= domain % bound);
    if (product === undefined) return [];
    const rank = Number(product / domain);
    selectedRows.push(availableRows.splice(rank, 1)[0]);
  }
  return selectedRows.sort((first, second) => first - second);
}
