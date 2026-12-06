// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  type GPUCameraPoint
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS as BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {GPU_OBJECT_RELATION_FLAGS as RELATION} from '../../../src/pointcloud-analysis/object-relations/index';

type Point2 = readonly [number, number];
type Point3 = GPUCameraPoint;

export type RelationFixtureBox = {
  center: Point3;
  size: Point3;
  yaw?: number;
  up?: Point3;
  status?: number;
  classId?: number;
  objectId?: number;
  flags?: number;
};

type Box = {
  center: Point3;
  halfSize: Point3;
  up: Point3;
  heading: Point3;
  side: Point3;
  classId: number;
  partial: boolean;
  horizontalReference: Point3;
};

const MISSING = GPU_BACKGROUND_LABEL;

export function packRelationFixtureBoxes(boxes: readonly RelationFixtureBox[]): Uint32Array {
  const words = new Uint32Array(boxes.length * BOX.strideWords);
  const floats = new Float32Array(words.buffer);
  boxes.forEach(
    (
      {
        center,
        size,
        yaw = 0,
        up = [0, -1, 0],
        status = BOX_STATUS.ok,
        classId = 1,
        objectId,
        flags = 0
      },
      row
    ) => {
      const offset = row * BOX.strideWords;
      floats.set(center, offset + BOX.center);
      floats.set(size, offset + BOX.size);
      floats[offset + BOX.yaw] = yaw;
      floats.set(up, offset + BOX.up);
      words[offset + BOX.supportPixelCount] = 40;
      words[offset + BOX.status] = status;
      floats[offset + BOX.confidence] = 1;
      words[offset + BOX.classId] = classId;
      words[offset + BOX.objectId] = objectId ?? row;
      words[offset + BOX.flags] = flags;
    }
  );
  return words;
}

function dot(first: Point3, second: Point3): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function subtract(first: Point3, second: Point3): Point3 {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function scale(point: Point3, scalar: number): Point3 {
  return [point[0] * scalar, point[1] * scalar, point[2] * scalar];
}

function cross(first: Point3, second: Point3): Point3 {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function normalize(point: Point3): Point3 {
  return scale(point, 1 / Math.hypot(...point));
}

function readVector(values: Float32Array, firstWord: number): Point3 {
  return [values[firstWord], values[firstWord + 1], values[firstWord + 2]];
}

function decodeBox(words: Uint32Array, floats: Float32Array, row: number): Box | undefined {
  const base = row * BOX.strideWords;
  const center = readVector(floats, base + BOX.center);
  const size = readVector(floats, base + BOX.size);
  const yaw = floats[base + BOX.yaw];
  const rawUp = readVector(floats, base + BOX.up);
  const status = words[base + BOX.status];
  if (
    (status !== BOX_STATUS.ok && status !== BOX_STATUS.partial) ||
    center.some(value => !(Math.abs(value) <= 2 ** 32)) ||
    size.some(value => !(value <= 2 ** 36)) ||
    rawUp.some(value => !(Math.abs(value) <= 2 ** 24)) ||
    size.some(value => value < 2 ** -30) ||
    Math.hypot(...rawUp) < 2 ** -20 ||
    !(yaw >= Math.fround(-Math.PI / 2) && yaw <= 1.570796251296997)
  ) {
    return undefined;
  }
  const seed: Point3 = Math.abs(rawUp[0]) > Math.fround(0.9) ? [0, 0, 1] : [1, 0, 0];
  if (Math.hypot(...cross(rawUp, seed)) < Math.hypot(...rawUp) * 2 ** -20) return undefined;
  const up = normalize(rawUp);
  const horizontalReference = normalize(cross(up, cross(seed, up)));
  const across = cross(up, horizontalReference);
  const heading = horizontalReference.map(
    (component, axis) => component * Math.cos(yaw) + across[axis] * Math.sin(yaw)
  ) as unknown as Point3;
  const side = cross(up, heading);
  return {
    center,
    up,
    heading,
    side,
    halfSize: scale(size, 0.5),
    horizontalReference,
    classId: words[base + BOX.classId],
    partial:
      status === BOX_STATUS.partial ||
      (words[base + BOX.flags] & ~GPU_OBJECT_BOX_FLAGS.occupied) !== 0
  };
}

function polygonEdges(polygon: readonly Point2[]) {
  return polygon.map((point, index) => [point, polygon[(index + 1) % polygon.length]] as const);
}

function difference(first: Point2, second: Point2): Point2 {
  return [first[0] - second[0], first[1] - second[1]];
}

function determinant(first: Point2, second: Point2): number {
  return first[0] * second[1] - first[1] * second[0];
}

function determinantError(first: Point2, second: Point2): number {
  return 4 * Number.EPSILON * (Math.abs(first[0] * second[1]) + Math.abs(first[1] * second[0]));
}

/** Projects four corners into the subject's orthonormal horizontal plane. */
function getCorners(box: Box, subject: Box): Point2[] {
  const offset = subtract(box.center, subject.center);
  const center: Point2 = [dot(offset, subject.heading), dot(offset, subject.side)];
  const first = scale(box.heading, box.halfSize[0]);
  const second = scale(box.side, box.halfSize[2]);
  const corners: Point2[] = [];
  for (const [firstSign, secondSign] of [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1]
  ]) {
    const displacement = subtract(scale(first, firstSign), scale(second, -secondSign));
    corners.push([
      center[0] + dot(displacement, subject.heading),
      center[1] + dot(displacement, subject.side)
    ]);
  }
  return corners;
}

function containsPoint(polygon: readonly Point2[], point: Point2): boolean {
  return polygonEdges(polygon).every(([start, end]) => {
    const edge = difference(end, start);
    const displacement = difference(point, start);
    return determinant(edge, displacement) >= -determinantError(edge, displacement);
  });
}

// Intersection vertices are input corners inside the opposite polygon and edge crossings.
// This enumerates boundary intersections directly, independently of shader half-plane clipping.
function getIntersectionVertices(first: readonly Point2[], second: readonly Point2[]): Point2[] {
  const vertices = [
    ...first.filter(point => containsPoint(second, point)),
    ...second.filter(point => containsPoint(first, point))
  ];
  for (const [firstStart, firstEnd] of polygonEdges(first)) {
    for (const [secondStart, secondEnd] of polygonEdges(second)) {
      const firstDirection = difference(firstEnd, firstStart);
      const secondDirection = difference(secondEnd, secondStart);
      const denominator = determinant(firstDirection, secondDirection);
      if (Math.abs(denominator) <= determinantError(firstDirection, secondDirection)) continue;
      const offset = difference(secondStart, firstStart);
      const firstFraction = determinant(offset, secondDirection) / denominator;
      const secondFraction = determinant(offset, firstDirection) / denominator;
      if (firstFraction >= 0 && firstFraction <= 1 && secondFraction >= 0 && secondFraction <= 1) {
        vertices.push([
          firstStart[0] + firstFraction * firstDirection[0],
          firstStart[1] + firstFraction * firstDirection[1]
        ]);
      }
    }
  }
  return vertices;
}

function getIntersectionArea(vertices: Point2[]): number {
  if (vertices.length < 3) return 0;
  const meanX = vertices.reduce((sum, point) => sum + point[0], 0) / vertices.length;
  const meanY = vertices.reduce((sum, point) => sum + point[1], 0) / vertices.length;
  const polarAngle = (point: Point2) => Math.atan2(point[1] - meanY, point[0] - meanX);
  vertices.sort((first, second) => polarAngle(first) - polarAngle(second));
  return (
    Math.abs(
      polygonEdges(vertices).reduce((sum, [start, end]) => sum + determinant(start, end), 0)
    ) / 2
  );
}

function pointToEdge(point: Point2, start: Point2, end: Point2): number {
  const [edgeX, edgeY] = difference(end, start);
  const [offsetX, offsetY] = difference(point, start);
  const fraction = Math.min(
    1,
    Math.max(0, (offsetX * edgeX + offsetY * edgeY) / (edgeX ** 2 + edgeY ** 2))
  );
  return Math.hypot(offsetX - fraction * edgeX, offsetY - fraction * edgeY);
}

function getFootprintDistance(first: readonly Point2[], second: readonly Point2[]): number {
  const cornerToEdges = (corners: readonly Point2[], polygon: readonly Point2[]) =>
    corners.flatMap(corner =>
      polygonEdges(polygon).map(([start, end]) => pointToEdge(corner, start, end))
    );
  return Math.min(...cornerToEdges(first, second), ...cornerToEdges(second, first));
}

function getSolidCorners(center: Point3, axes: readonly Point3[], halfSize: Point3): Point3[] {
  return Array.from({length: 8}, (_, corner) =>
    axes.reduce(
      (point, axis, dimension) =>
        subtract(point, scale(axis, (corner & (1 << dimension) ? -1 : 1) * halfSize[dimension])),
      center
    )
  );
}

function getSolidEdges(corners: readonly Point3[]) {
  return corners.flatMap((corner, index) =>
    [1, 2, 4].filter(bit => (index & bit) === 0).map(bit => [corner, corners[index | bit]] as const)
  );
}

function getVertexDistance(
  vertex: Point3,
  center: Point3,
  axes: readonly Point3[],
  halfSize: Point3
): number {
  return Math.hypot(
    ...axes.map((axis, dimension) =>
      Math.max(0, Math.abs(dot(subtract(vertex, center), axis)) - halfSize[dimension])
    )
  );
}

function getInteriorEdgeDistance(
  first: readonly [Point3, Point3],
  second: readonly [Point3, Point3]
): number {
  // Solve the normal equations for the two fractional edge positions.
  const firstDirection = subtract(first[1], first[0]);
  const secondDirection = subtract(second[1], second[0]);
  const offset = subtract(second[0], first[0]);
  const firstSquared = dot(firstDirection, firstDirection);
  const secondSquared = dot(secondDirection, secondDirection);
  const mutual = dot(firstDirection, secondDirection);
  const firstProjection = dot(firstDirection, offset);
  const secondProjection = dot(secondDirection, offset);
  const determinant = firstSquared * secondSquared - mutual * mutual;
  if (determinant <= 0) return Infinity;
  const firstFraction = (secondSquared * firstProjection - mutual * secondProjection) / determinant;
  const secondFraction = (mutual * firstProjection - firstSquared * secondProjection) / determinant;
  if (Math.min(firstFraction, secondFraction) < 0 || Math.max(firstFraction, secondFraction) > 1)
    return Infinity;
  return Math.hypot(
    ...subtract(
      subtract(scale(firstDirection, firstFraction), scale(secondDirection, secondFraction)),
      offset
    )
  );
}

function getMixedBoxDistance(first: Box, second: Box): number {
  const firstAxes = [first.heading, first.up, first.side];
  const secondAxes = [second.heading, second.up, second.side];
  const origin: Point3 = [0, 0, 0];
  const secondCenter = subtract(second.center, first.center);
  const firstCorners = getSolidCorners(origin, firstAxes, first.halfSize);
  const secondCorners = getSolidCorners(secondCenter, secondAxes, second.halfSize);
  const axes = [
    ...firstAxes,
    ...secondAxes,
    ...firstAxes.flatMap(firstAxis => secondAxes.map(secondAxis => cross(firstAxis, secondAxis)))
  ];
  const separate = axes.some(axis => {
    const firstProjections = firstCorners.map(corner => dot(corner, axis));
    const secondProjections = secondCorners.map(corner => dot(corner, axis));
    return (
      Math.max(...firstProjections) < Math.min(...secondProjections) ||
      Math.max(...secondProjections) < Math.min(...firstProjections)
    );
  });
  if (!separate) return 0;
  const firstEdges = getSolidEdges(firstCorners);
  const secondEdges = getSolidEdges(secondCorners);
  return Math.min(
    ...firstCorners.map(corner =>
      getVertexDistance(corner, secondCenter, secondAxes, second.halfSize)
    ),
    ...secondCorners.map(corner => getVertexDistance(corner, origin, firstAxes, first.halfSize)),
    ...firstEdges.flatMap(firstEdge =>
      secondEdges.map(secondEdge => getInteriorEdgeDistance(firstEdge, secondEdge))
    )
  );
}

// Enumerate all six face plane hits and keep the first one within all the face bounds.
function getFirstRayHit(origin: Point3, endpoint: Point3, box: Box): number {
  const axes = [box.heading, box.up, box.side];
  const localOrigin = axes.map(axis => dot(subtract(origin, box.center), axis));
  const ray = subtract(endpoint, origin);
  const length = Math.hypot(...ray);
  const localDirection = axes.map(axis => dot(scale(ray, 1 / length), axis));
  if (localOrigin.every((coordinate, axis) => Math.abs(coordinate) <= box.halfSize[axis])) return 0;
  if (length === 0) return Number.POSITIVE_INFINITY;
  let firstHit = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 3; axis++) {
    if (localDirection[axis] === 0) continue;
    for (const side of [-1, 1]) {
      const meters = (side * box.halfSize[axis] - localOrigin[axis]) / localDirection[axis];
      if (
        meters >= 0 &&
        meters <= length &&
        localOrigin.every((coordinate, component) => {
          const step = meters * localDirection[component];
          const rounding =
            16 * Number.EPSILON * (Math.abs(coordinate) + Math.abs(step) + box.halfSize[component]);
          return Math.abs(coordinate + step) <= box.halfSize[component] + rounding;
        })
      ) {
        firstHit = Math.min(firstHit, meters);
      }
    }
  }
  return firstHit;
}

function levelBox(box: Box, pairUp: Point3): Box {
  // Rodrigues rotation using cross(source, destination) as the sine-scaled rotation axis.
  const axis = cross(box.up, pairUp);
  const firstCross = cross(axis, box.heading);
  const secondCross = cross(axis, firstCross);
  const heading = normalize(
    subtract(
      subtract(box.heading, scale(firstCross, -1)),
      scale(secondCross, -1 / (1 + dot(box.up, pairUp)))
    )
  );
  return {...box, up: pairUp, heading, side: cross(pairUp, heading)};
}

function getParallelBoxMetrics(
  subject: Box,
  reference: Box,
  parameters: Float32Array,
  resolvedGravity: boolean
) {
  const height = dot(subtract(subject.center, reference.center), subject.up);
  const subjectBottom = height - subject.halfSize[1];
  const subjectTop = height + subject.halfSize[1];
  const referenceBottom = -reference.halfSize[1];
  const referenceTop = reference.halfSize[1];
  const subjectCorners = getCorners(subject, subject);
  const referenceCorners = getCorners(reference, subject);
  const intersection = getIntersectionVertices(subjectCorners, referenceCorners);
  const distance = Math.hypot(
    intersection.length ? 0 : getFootprintDistance(subjectCorners, referenceCorners),
    Math.max(0, subjectBottom - referenceTop, referenceBottom - subjectTop)
  );
  let flags = 0;
  if (resolvedGravity) {
    const areaFraction = Math.min(
      1,
      getIntersectionArea(intersection) / (4 * subject.halfSize[0] * subject.halfSize[2])
    );
    const sharedHeight = Math.max(
      0,
      Math.min(subjectTop, referenceTop) - Math.max(subjectBottom, referenceBottom)
    );
    const volumeFraction = (areaFraction * sharedHeight) / (2 * subject.halfSize[1]);
    if (subjectBottom - referenceTop > parameters[9]) flags |= RELATION.above;
    if (referenceBottom - subjectTop > parameters[9]) flags |= RELATION.below;
    if (
      height > 0 &&
      Math.abs(subjectBottom - referenceTop) <= parameters[10] &&
      areaFraction > 0 &&
      areaFraction >= parameters[11]
    )
      flags |= RELATION.on;
    if (volumeFraction > 0 && volumeFraction >= parameters[12]) flags |= RELATION.inside;
  }
  return {distance, flags};
}

/** Float64 reference for small, fixed GPU fixtures. Only distances round to float32 at publication. */
export function computeObjectRelationsReference(
  words: Uint32Array,
  parameters: Float32Array,
  inputComplete = true
) {
  const count = words.length / BOX.strideWords;
  const geometry = new Float32Array(words.buffer, words.byteOffset, words.length);
  const boxes = Array.from({length: count}, (_, row) => decodeBox(words, geometry, row));
  const flags = new Uint32Array(count ** 2);
  const distance = new Float32Array(count ** 2).fill(NaN);
  const nearestRows = new Uint32Array(count ** 2).fill(MISSING);
  const visibility = new Uint32Array(count);
  const viewpoint = readVector(parameters, 0);
  const cameraRight = readVector(parameters, 3);
  const cameraForward = readVector(parameters, 6);
  const invalidCount = boxes.filter(box => !box).length;
  let unresolvedCount = 0;
  let complete = inputComplete && !boxes.some(box => !box || box.partial);
  const maximumUpSineSquared = parameters[15];
  const upToleranceUsable =
    maximumUpSineSquared >= 0 && maximumUpSineSquared <= Math.fround(Math.sin(Math.PI / 12) ** 2);
  const settingsUsable =
    parameters.every(Number.isFinite) &&
    [9, 10, 11, 12, 13, 14].every(
      word =>
        parameters[word] >= 0 && parameters[word] <= (word === 11 || word === 12 ? 1 : 2 ** 24)
    ) &&
    upToleranceUsable &&
    viewpoint.every(component => Math.abs(component) <= 2 ** 32) &&
    Math.abs(dot(cameraRight, cameraRight) - 1) <= 1e-4 &&
    Math.abs(dot(cameraForward, cameraForward) - 1) <= 1e-4 &&
    Math.abs(dot(cameraRight, cameraForward)) <= 1e-4;
  if (count !== 0 && !settingsUsable) complete = false;

  boxes.forEach((subject, subjectRow) => {
    if (!subject) return;
    if (settingsUsable) {
      const subjectHit = getFirstRayHit(viewpoint, subject.center, subject);
      visibility[subjectRow] = Number(
        !boxes.some(
          (blocker, blockerRow) =>
            blocker &&
            blockerRow !== subjectRow &&
            subjectHit - getFirstRayHit(viewpoint, subject.center, blocker) > parameters[14]
        )
      );
    }
    const neighbors: {row: number; distance: number; classId: number}[] = [];
    boxes.forEach((reference, referenceRow) => {
      if (!reference || referenceRow === subjectRow) return;
      const identicalUp = subject.up.every((component, index) => component === reference.up[index]);
      const identicalBasis =
        identicalUp &&
        subject.horizontalReference.every(
          (component, index) => component === reference.horizontalReference[index]
        );
      const upCosine = dot(subject.up, reference.up);
      const angle = Math.atan2(Math.hypot(...cross(subject.up, reference.up)), upCosine);
      const compatibleUp =
        identicalUp || (upToleranceUsable && angle <= Math.asin(Math.sqrt(maximumUpSineSquared)));
      const halfSizes = [...subject.halfSize, ...reference.halfSize];
      const resolvedGravity =
        compatibleUp && Math.max(...halfSizes) <= 2 ** 20 * Math.min(...halfSizes);
      if (!resolvedGravity) {
        unresolvedCount++;
        complete = false;
      }
      if (!settingsUsable) return;
      const delta = subtract(subject.center, reference.center);
      const pair = subjectRow * count + referenceRow;
      let relation = RELATION.valid;
      if (identicalBasis) {
        const metrics = getParallelBoxMetrics(subject, reference, parameters, resolvedGravity);
        distance[pair] = metrics.distance;
        relation |= metrics.flags;
      } else {
        distance[pair] =
          subjectRow < referenceRow
            ? getMixedBoxDistance(subject, reference)
            : getMixedBoxDistance(reference, subject);
        if (resolvedGravity) {
          const pairUp = normalize(subtract(subject.up, scale(reference.up, -1)));
          relation |= getParallelBoxMetrics(
            levelBox(subject, pairUp),
            levelBox(reference, pairUp),
            parameters,
            true
          ).flags;
          if (!identicalUp) relation |= RELATION.approximation;
        }
      }
      const lateral = dot(delta, cameraRight);
      const depth = dot(delta, cameraForward);
      if (lateral < -parameters[13]) relation |= RELATION.left;
      if (lateral > parameters[13]) relation |= RELATION.right;
      if (depth < -parameters[13]) relation |= RELATION.inFront;
      if (depth > parameters[13]) relation |= RELATION.behind;
      if (visibility[subjectRow]) relation |= RELATION.visible;
      flags[pair] = relation;
      neighbors.push({row: referenceRow, distance: distance[pair], classId: reference.classId});
    });
    neighbors.sort((first, second) => first.distance - second.distance || first.row - second.row);
    const classes = new Set<number>();
    neighbors.forEach((neighbor, rank) => {
      nearestRows[subjectRow * count + rank] = neighbor.row;
      if (neighbor.classId !== MISSING && !classes.has(neighbor.classId)) {
        flags[subjectRow * count + neighbor.row] |= RELATION.nearestOfClass;
        classes.add(neighbor.classId);
      }
    });
  });
  return {
    flags,
    distance,
    nearestRows,
    visibility,
    complete: Number(complete),
    invalidCount,
    unresolvedCount
  };
}
