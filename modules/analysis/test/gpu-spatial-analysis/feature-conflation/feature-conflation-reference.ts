// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_FEATURE_CONFLATION_CHANGE as CHANGE,
  GPU_FEATURE_CONFLATION_NO_ROW as NO_ROW
} from '../../../src/gpu-spatial-analysis/feature-conflation/feature-conflation-types';
import {
  getGPUFeatureConflationParameterValues,
  type GPUFeatureConflationParameters
} from '../../../src/gpu-spatial-analysis/feature-conflation/feature-conflation-parameters';

export type Point = readonly [number, number];
export type Ring = readonly Point[];
export type Feature = readonly Ring[][];
type Segment = readonly [Point, Point];
type Box = {minimum: Point; maximum: Point};

export function rectangle(left: number, bottom: number, right: number, top: number): Ring {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top]
  ];
}

export function building(left: number, bottom: number, right: number, top: number): Feature {
  return [[rectangle(left, bottom, right, top)]];
}

export function flattenConflationGeometry(features: readonly Feature[]) {
  const positions: number[] = [];
  const featureOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  for (const feature of features) {
    for (const polygon of feature) {
      for (const ring of polygon) {
        for (const point of ring) positions.push(...point);
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    featureOffsets.push(polygonOffsets.length - 1);
  }
  return {
    positions: Float32Array.from(positions),
    featureOffsets: Uint32Array.from(featureOffsets),
    polygonOffsets: Uint32Array.from(polygonOffsets),
    ringOffsets: Uint32Array.from(ringOffsets)
  };
}

const difference = (first: Point, second: Point): Point => [
  first[0] - second[0],
  first[1] - second[1]
];
const cross = (first: Point, second: Point) => first[0] * second[1] - first[1] * second[0];
const segments = (ring: Ring): Segment[] =>
  ring.map((point, index) => [point, ring[(index + 1) % ring.length]]);

function measureFeature(feature: Feature) {
  const edges = feature.flatMap(polygon => polygon.flatMap(segments));
  const vertices = edges.map(edge => edge[0]);
  const horizontal = vertices.map(point => point[0]);
  const vertical = vertices.map(point => point[1]);
  const bounds: Box = {
    minimum: [Math.min(...horizontal), Math.min(...vertical)],
    maximum: [Math.max(...horizontal), Math.max(...vertical)]
  };
  const integrals = [0, 0, 0, 0, 0, 0];
  for (const polygon of feature) {
    for (const [ringIndex, ring] of polygon.entries()) {
      const ringIntegrals = [0, 0, 0, 0, 0, 0];
      // Translate before integrating so translated copies have identical moments in this frame.
      for (const [first, second] of segments(ring)) {
        const [firstX, firstY] = difference(first, bounds.minimum);
        const [secondX, secondY] = difference(second, bounds.minimum);
        const wedge = firstX * secondY - secondX * firstY;
        ringIntegrals[0] += wedge / 2;
        ringIntegrals[1] += (wedge * (firstX + secondX)) / 6;
        ringIntegrals[2] += (wedge * (firstY + secondY)) / 6;
        ringIntegrals[3] += (wedge * (firstX ** 2 + firstX * secondX + secondX ** 2)) / 12;
        ringIntegrals[4] += (wedge * (firstY ** 2 + firstY * secondY + secondY ** 2)) / 12;
        ringIntegrals[5] +=
          (wedge *
            (2 * firstX * firstY + firstX * secondY + secondX * firstY + 2 * secondX * secondY)) /
          24;
      }
      const sign = Math.sign(ringIntegrals[0]) * (ringIndex === 0 ? 1 : -1);
      ringIntegrals.forEach((value, index) => {
        integrals[index] += sign * value;
      });
    }
  }
  const [area, firstMomentX, firstMomentY, secondMomentX, secondMomentY, mixedMoment] = integrals;
  const localCentroid: Point = [firstMomentX / area, firstMomentY / area];
  const centralX = secondMomentX - area * localCentroid[0] ** 2;
  const centralY = secondMomentY - area * localCentroid[1] ** 2;
  const centralMixed = mixedMoment - area * localCentroid[0] * localCentroid[1];
  const trace = centralX + centralY;
  const axial = trace > 0 && Math.hypot(centralX - centralY, 2 * centralMixed) > 1e-5 * trace;
  const angle = axial ? Math.atan2(2 * centralMixed, centralX - centralY) / 2 : null;
  return {area, localCentroid, angle, edges, bounds};
}

function crossingAbscissa(first: Segment, second: Segment): number | undefined {
  const firstVector = difference(first[1], first[0]);
  const secondVector = difference(second[1], second[0]);
  const denominator = cross(firstVector, secondVector);
  if (denominator === 0) return undefined;
  const originDifference = difference(second[0], first[0]);
  const firstFraction = cross(originDifference, secondVector) / denominator;
  const secondFraction = cross(originDifference, firstVector) / denominator;
  if (firstFraction > 0 && firstFraction < 1 && secondFraction > 0 && secondFraction < 1) {
    return first[0][0] + firstFraction * firstVector[0];
  }
  return undefined;
}

function sliceAt(edges: Segment[], horizontal: number): number[] {
  return edges
    .flatMap(([[startX, startY], [endX, endY]]) => {
      if (horizontal <= Math.min(startX, endX) || horizontal >= Math.max(startX, endX)) return [];
      return [startY + ((endY - startY) * (horizontal - startX)) / (endX - startX)];
    })
    .sort((first, second) => first - second);
}

/**
 * Float64 intersection area under GEOS's planar polygon-set semantics. Between consecutive
 * vertex/crossing abscissae the vertical overlap length is linear, so the midpoint gives the
 * slab integral. The GPU instead clips signed fan triangles.
 */
export function intersectionArea(first: Segment[], second: Segment[]): number {
  const stops = new Set([...first, ...second].flatMap(edge => edge.map(point => point[0])));
  for (const firstEdge of first) {
    for (const secondEdge of second) {
      const crossing = crossingAbscissa(firstEdge, secondEdge);
      if (crossing !== undefined) stops.add(crossing);
    }
  }
  const sorted = [...stops].sort((left, right) => left - right);
  let area = 0;
  for (let index = 1; index < sorted.length; index++) {
    const width = sorted[index] - sorted[index - 1];
    const horizontal = sorted[index - 1] + width / 2;
    const leftSlice = sliceAt(first, horizontal);
    const rightSlice = sliceAt(second, horizontal);
    for (let left = 0, right = 0; left < leftSlice.length && right < rightSlice.length; ) {
      const lower = Math.max(leftSlice[left], rightSlice[right]);
      const upper = Math.min(leftSlice[left + 1], rightSlice[right + 1]);
      area += Math.max(0, upper - lower) * width;
      if (leftSlice[left + 1] < rightSlice[right + 1]) left += 2;
      else right += 2;
    }
  }
  return area;
}

function pointSegmentDistance(point: Point, [start, finish]: Segment): number {
  const [edgeX, edgeY] = difference(finish, start);
  const [distanceX, distanceY] = difference(point, start);
  const squared = edgeX ** 2 + edgeY ** 2;
  const projection = squared === 0 ? 0 : (distanceX * edgeX + distanceY * edgeY) / squared;
  const fraction = Math.max(0, Math.min(1, projection));
  return Math.hypot(distanceX - fraction * edgeX, distanceY - fraction * edgeY);
}

/** GEOS DiscreteHausdorffDistance on boundaries, without densification: vertices to segments. */
function hausdorff(left: Segment[], right: Segment[]): number {
  const directed = (first: Segment[], second: Segment[]) =>
    Math.max(
      ...first.map(([point]) => Math.min(...second.map(edge => pointSegmentDistance(point, edge))))
    );
  return Math.max(directed(left, right), directed(right, left));
}

// Reconstruct the float64 geometry from the same packed positions and offsets used in WebGPU.
function unpackReferenceFeatures(features: readonly Feature[]): Feature[] {
  const {positions, featureOffsets, polygonOffsets, ringOffsets} =
    flattenConflationGeometry(features);
  const mapRange = <Value>(offsets: Uint32Array, row: number, map: (child: number) => Value) => {
    const start = offsets[row];
    return Array.from({length: offsets[row + 1] - start}, (_, index) => map(start + index));
  };
  return features.map((_, feature) =>
    mapRange(featureOffsets, feature, polygon =>
      mapRange(polygonOffsets, polygon, ring =>
        mapRange(
          ringOffsets,
          ring,
          (vertex): Point => [positions[2 * vertex], positions[2 * vertex + 1]]
        )
      )
    )
  );
}

export type ReferencePair = {
  leftRow: number;
  rightRow: number;
  distances: [number, number, number, number];
  scores: [number, number, number];
};

export function referenceConflation(
  leftFeatures: readonly Feature[],
  rightFeatures: readonly Feature[],
  parameters: GPUFeatureConflationParameters = {}
) {
  const [
    searchDistance,
    distanceScale,
    minimumMatchScore,
    minimumGroupIoU,
    minimumUnchangedIoU,
    unchangedDistance,
    maximumMovedShapeDistance,
    minimumMovedAreaRatio,
    maximumMovedOrientationDifference
  ] = getGPUFeatureConflationParameterValues(parameters);
  const left = unpackReferenceFeatures(leftFeatures).map(measureFeature);
  const right = unpackReferenceFeatures(rightFeatures).map(measureFeature);
  const pairs: ReferencePair[] = [];
  for (const [leftRow, first] of left.entries()) {
    for (const [rightRow, second] of right.entries()) {
      if (
        [0, 1].some(
          axis =>
            first.bounds.minimum[axis] - second.bounds.maximum[axis] > searchDistance ||
            second.bounds.minimum[axis] - first.bounds.maximum[axis] > searchDistance
        )
      )
        continue;
      const overlap = intersectionArea(first.edges, second.edges);
      const intersectionOverUnion = overlap / (first.area + second.area - overlap);
      const areaRatio = Math.min(first.area, second.area) / Math.max(first.area, second.area);
      const originOffset = difference(first.bounds.minimum, second.bounds.minimum);
      const localOffset = difference(first.localCentroid, second.localCentroid);
      const offset: Point = [originOffset[0] + localOffset[0], originOffset[1] + localOffset[1]];
      const centroidDistance = Math.hypot(...offset);
      const boundaryDistance = hausdorff(first.edges, second.edges);
      const movedBoundary = second.edges.map(
        ([start, finish]): Segment => [
          [start[0] + offset[0], start[1] + offset[1]],
          [finish[0] + offset[0], finish[1] + offset[1]]
        ]
      );
      const alignedDistance = hausdorff(first.edges, movedBoundary);
      const angleDifference =
        first.angle === null || second.angle === null ? 0 : Math.abs(first.angle - second.angle);
      const angle = Math.min(angleDifference, Math.PI - angleDifference);
      const distanceSimilarity = (distance: number) => Math.max(0, 1 - distance / distanceScale);
      const score =
        0.35 * intersectionOverUnion +
        0.2 * distanceSimilarity(boundaryDistance) +
        0.2 * distanceSimilarity(centroidDistance) +
        0.1 * (1 - angle / (Math.PI / 2)) +
        0.15 * areaRatio;
      pairs.push({
        leftRow,
        rightRow,
        distances: [boundaryDistance, centroidDistance, angle, alignedDistance],
        scores: [intersectionOverUnion, areaRatio, score]
      });
    }
  }

  const featureCount = left.length + right.length;
  const best: (ReferencePair | undefined)[] = Array(featureCount).fill(undefined);
  const neighbors: number[][] = Array.from({length: featureCount}, () => []);
  // Decisions compare the published float32 metrics. Return float64 metrics for accuracy checks.
  const matchingScore = (pair: ReferencePair) => Math.fround(pair.scores[2]);
  for (const pair of [...pairs].sort(
    (first, second) =>
      matchingScore(second) - matchingScore(first) ||
      first.leftRow - second.leftRow ||
      first.rightRow - second.rightRow
  )) {
    const {leftRow, rightRow, scores} = pair;
    const rightNode = left.length + rightRow;
    const intersectionOverUnion = Math.fround(scores[0]);
    if (matchingScore(pair) >= minimumMatchScore) {
      best[leftRow] ??= pair;
      best[rightNode] ??= pair;
    }
    if (intersectionOverUnion > 0 && intersectionOverUnion >= minimumGroupIoU) {
      neighbors[leftRow].push(rightNode);
      neighbors[rightNode].push(leftRow);
    }
  }
  const output = Array.from({length: featureCount}, (_, node) => {
    const pair = best[node];
    if (!pair || pair !== best[pair.leftRow] || pair !== best[left.length + pair.rightRow]) {
      return {
        matchRow: NO_ROW,
        componentRow: NO_ROW,
        changeClass: node < left.length ? CHANGE.removed : CHANGE.added
      };
    }
    const {distances, scores} = pair;
    const [boundaryDistance, centroidDistance, angle, alignedDistance] = distances.map(Math.fround);
    const [intersectionOverUnion, areaRatio] = scores.map(Math.fround);
    let changeClass: number = CHANGE.reshaped;
    if (intersectionOverUnion >= minimumUnchangedIoU && boundaryDistance <= unchangedDistance)
      changeClass = CHANGE.unchanged;
    else if (
      centroidDistance > unchangedDistance &&
      alignedDistance <= maximumMovedShapeDistance &&
      areaRatio >= minimumMovedAreaRatio &&
      angle <= maximumMovedOrientationDifference
    )
      changeClass = CHANGE.moved;
    return {
      matchRow: node < left.length ? pair.rightRow : pair.leftRow,
      componentRow: NO_ROW,
      changeClass
    };
  });

  const visited = new Set<number>();
  let maximumLabelDistance = 0;
  for (let root = 0; root < featureCount; root++) {
    if (visited.has(root) || neighbors[root].length === 0) continue;
    const queue = [{node: root, distance: 0}];
    visited.add(root);
    for (const {node, distance} of queue) {
      maximumLabelDistance = Math.max(maximumLabelDistance, distance);
      for (const neighbor of neighbors[node]) {
        if (visited.has(neighbor)) continue;
        visited.add(neighbor);
        queue.push({node: neighbor, distance: distance + 1});
      }
    }
    const leftCount = queue.filter(({node}) => node < left.length).length;
    const rightCount = queue.length - leftCount;
    const groupChange =
      leftCount === 1 && rightCount > 1
        ? CHANGE.split
        : leftCount > 1 && rightCount === 1
          ? CHANGE.merged
          : leftCount > 1 && rightCount > 1
            ? CHANGE.reshaped
            : undefined;
    for (const {node} of queue) {
      output[node].componentRow = root;
      if (groupChange !== undefined) output[node].changeClass = groupChange;
    }
  }
  return {
    pairs,
    left: output.slice(0, left.length),
    right: output.slice(left.length),
    maximumLabelDistance
  };
}
