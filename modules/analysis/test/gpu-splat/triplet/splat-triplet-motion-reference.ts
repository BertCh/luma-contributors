// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {reconstructTripletOnCPU, type Point, type Triplet} from './splat-triplet-reference';

type MotionTriplet = {points: Triplet; sourceId: number; mask: number};

const ZERO: Point = [0, 0, 0];
const ZERO_VECTORS = [ZERO, ZERO, ZERO] as const;
const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function packVector(vector: Point): Point {
  return [Math.fround(vector[0]), Math.fround(vector[1]), Math.fround(vector[2])];
}

function packTriplet(points: Triplet): Triplet {
  return [packVector(points[0]), packVector(points[1]), packVector(points[2])];
}

function isDifferenceOutOfRange(first: Point, second: Point): boolean {
  return first.some((coordinate, index) => {
    const other = second[index];
    if (Math.sign(coordinate) === Math.sign(other)) return false;
    const larger = Math.max(Math.abs(coordinate), Math.abs(other));
    const smaller = Math.min(Math.abs(coordinate), Math.abs(other));
    // Subtract the larger magnitude from the float32 limit in float64. This preserves a small
    // operand that could disappear if it were added directly to a value near the limit.
    return smaller > MAXIMUM_FLOAT32 - larger;
  });
}

function getProjectedAxes(points: Triplet): readonly [Point, Point] {
  const [centre, firstPoint, secondPoint] = points;
  const firstAxis = packVector(subtract(firstPoint, centre));
  const secondEdge = packVector(subtract(secondPoint, centre));
  // Subtract the parallel projection in double precision. The shader uses a double cross.
  const firstLength = Math.hypot(...firstAxis);
  const direction = firstAxis.map(component => component / firstLength);
  const projection = direction.reduce(
    (sum, component, index) => sum + component * secondEdge[index],
    0
  );
  return [
    firstAxis,
    [
      secondEdge[0] - direction[0] * projection,
      secondEdge[1] - direction[1] * projection,
      secondEdge[2] - direction[2] * projection
    ]
  ];
}

/** Float64 projection and the existing decoder oracle's exact integer covariance sign checks. */
export function measureTripletMotionOnCPU(deformed: MotionTriplet, reference: MotionTriplet) {
  if (!deformed.mask || !reference.mask) return {vectors: ZERO_VECTORS, rowStatus: 0};
  const invalid = {vectors: ZERO_VECTORS, rowStatus: 8};
  if (deformed.sourceId !== reference.sourceId) return invalid;
  const deformedPoints = packTriplet(deformed.points);
  const referencePoints = packTriplet(reference.points);
  const deformedMoments = reconstructTripletOnCPU(deformedPoints);
  const referenceMoments = reconstructTripletOnCPU(referencePoints);
  const referenceCentre = referencePoints[0];
  if (
    deformedMoments.invalid ||
    referenceMoments.invalid ||
    isDifferenceOutOfRange(referencePoints[1], referenceCentre) ||
    isDifferenceOutOfRange(referencePoints[2], referenceCentre) ||
    isDifferenceOutOfRange(deformedPoints[0], referenceCentre)
  ) {
    return invalid;
  }
  const displacement = packVector(subtract(deformedPoints[0], referenceCentre));
  if (deformedMoments.degenerate || referenceMoments.degenerate) {
    return {vectors: [displacement, ZERO, ZERO] as const, rowStatus: 5};
  }
  const [firstAxis, secondAxis] = getProjectedAxes(deformedPoints);
  const [referenceFirstAxis, referenceSecondAxis] = getProjectedAxes(referencePoints);
  return {
    vectors: [
      displacement,
      packVector(subtract(firstAxis, referenceFirstAxis)),
      packVector(subtract(secondAxis, referenceSecondAxis))
    ] as const,
    rowStatus: 3
  };
}
