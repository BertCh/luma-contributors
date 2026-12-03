// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUMapGeneralizationMode} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-map-generalization';
import type {GPUMapGeneralizationParameters} from '../../../src/gpu-spatial-analysis/map-generalization/map-generalization-parameters';

export type Point = readonly [number, number];
export type Ring = readonly Point[];
type Feature = {source: number; members: number[]; geometry: Ring; kind: number};

export function rectangle(left: number, bottom: number, right: number, top: number): Ring {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top]
  ];
}

export const BUILDING_GROUPS = [
  rectangle(0, 0, 2, 2),
  rectangle(3, 0, 5, 2),
  rectangle(20, 0, 22, 2),
  rectangle(40, 0, 42, 2)
];

export const CHAIN = [
  rectangle(0, 0, 2, 2),
  [
    [3, 0],
    [3, 2],
    [5, 2],
    [5, 0],
    [3, 0]
  ] as const,
  rectangle(6, 0, 8, 2),
  rectangle(15, 0, 17, 2)
];

export const INTERIOR_NEIGHBOUR = [
  rectangle(0, 0, 8, 1),
  rectangle(0, 2, 1, 8),
  rectangle(3, 3, 4, 4)
];

export const COLLAPSE_FEATURES = [
  [
    [0, 0],
    [3, 0],
    [0, 2]
  ] as const,
  rectangle(10, 0, 20, 2),
  rectangle(30, 0, 34, 4),
  rectangle(21, 0, 25, 4)
];

export const CANCELLATION_TRIANGLE: Ring = [
  [0, 0],
  [24585, 24582],
  [24582, 24579]
];
export const CENTROID_TRAPEZOID: Ring = [
  [0, 0],
  [4, 0],
  [2, 2],
  [0, 2]
];
export const SHARED_EDGE = [rectangle(0, 0, 1, 1), rectangle(1, 0, 3, 2)];
export const GREEDY_SHORTFALL = [-1, 3, 9].map(left => rectangle(left, -1, left + 2, 1));

function withoutClosure(ring: Ring): Ring {
  const first = ring[0];
  const last = ring[ring.length - 1];
  return first[0] === last[0] && first[1] === last[1] ? ring.slice(0, -1) : ring;
}

function turn(first: Point, second: Point, third: Point): number {
  return (
    (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (third[0] - first[0])
  );
}

function areaAndCenter(ring: Ring): {area: number; center: Point} {
  let crossSum = 0;
  let weightedX = 0;
  let weightedY = 0;
  for (let vertex = 0; vertex < ring.length; vertex++) {
    const [firstX, firstY] = ring[vertex];
    const [lastX, lastY] = ring[(vertex + 1) % ring.length];
    const cross = firstX * lastY - firstY * lastX;
    crossSum += cross;
    weightedX += (firstX + lastX) * cross;
    weightedY += (firstY + lastY) * cross;
  }
  return {
    area: Math.abs(crossSum) / 2,
    center: [weightedX / (3 * crossSum), weightedY / (3 * crossSum)]
  };
}

function contains(ring: Ring, point: Point): boolean {
  // Independent ray test. Segment checks below include the boundary itself.
  let inside = false;
  for (let vertex = 0; vertex < ring.length; vertex++) {
    const [firstX, firstY] = ring[vertex];
    const [lastX, lastY] = ring[(vertex + 1) % ring.length];
    if (
      firstY > point[1] !== lastY > point[1] &&
      point[0] < firstX + ((lastX - firstX) * (point[1] - firstY)) / (lastY - firstY)
    ) {
      inside = !inside;
    }
  }
  return inside;
}

function pointToSegment(point: Point, first: Point, last: Point): number {
  const deltaX = last[0] - first[0];
  const deltaY = last[1] - first[1];
  const norm = deltaX ** 2 + deltaY ** 2;
  const fraction =
    norm === 0
      ? 0
      : Math.max(
          0,
          Math.min(1, ((point[0] - first[0]) * deltaX + (point[1] - first[1]) * deltaY) / norm)
        );
  return Math.hypot(
    point[0] - first[0] - fraction * deltaX,
    point[1] - first[1] - fraction * deltaY
  );
}

export function footprintGap(first: Ring, second: Ring): number {
  if (
    (first.length > 2 && contains(first, second[0])) ||
    (second.length > 2 && contains(second, first[0]))
  )
    return 0;
  let gap = Infinity;
  for (let firstEdge = 0; firstEdge < first.length; firstEdge++) {
    const firstStart = first[firstEdge];
    const firstEnd = first[(firstEdge + 1) % first.length];
    for (let secondEdge = 0; secondEdge < second.length; secondEdge++) {
      const secondStart = second[secondEdge];
      const secondEnd = second[(secondEdge + 1) % second.length];
      if (
        turn(firstStart, firstEnd, secondStart) * turn(firstStart, firstEnd, secondEnd) < 0 &&
        turn(secondStart, secondEnd, firstStart) * turn(secondStart, secondEnd, firstEnd) < 0
      )
        return 0;
      gap = Math.min(
        gap,
        pointToSegment(firstStart, secondStart, secondEnd),
        pointToSegment(firstEnd, secondStart, secondEnd),
        pointToSegment(secondStart, firstStart, firstEnd),
        pointToSegment(secondEnd, firstStart, firstEnd)
      );
    }
  }
  return gap;
}

function convexHull(rings: readonly Ring[]): Ring {
  const ordered = rings
    .flat()
    .sort((first, second) => first[0] - second[0] || first[1] - second[1]);
  const unique = ordered.filter(
    (point, index) =>
      index === 0 || ordered[index - 1][0] !== point[0] || ordered[index - 1][1] !== point[1]
  );
  const boundary = (points: Ring): Point[] => {
    const chain: Point[] = [];
    for (const point of points) {
      while (chain.length > 1 && turn(chain[chain.length - 2], chain[chain.length - 1], point) <= 0)
        chain.pop();
      chain.push(point);
    }
    return chain.slice(0, -1);
  };
  return [...boundary(unique), ...boundary([...unique].reverse())];
}

function components(rings: readonly Ring[], distanceLimit: number): number[][] {
  const unseen = new Set(rings.map((_, index) => index));
  const groups: number[][] = [];
  for (const first of unseen) {
    unseen.delete(first);
    const group = [first];
    for (let visit = 0; visit < group.length; visit++) {
      for (const other of unseen) {
        if (footprintGap(rings[group[visit]], rings[other]) > distanceLimit) continue;
        unseen.delete(other);
        group.push(other);
      }
    }
    groups.push(group);
  }
  return groups;
}

function typificationOrder(rings: readonly Ring[], targetCount: number): number[] {
  const centers = rings.map(ring => areaAndCenter(ring).center);
  const horizontal = centers.map(point => point[0]);
  const vertical = centers.map(point => point[1]);
  const minimumX = Math.min(...horizontal);
  const minimumY = Math.min(...vertical);
  const side = Math.ceil(Math.sqrt(targetCount));
  const width =
    Math.max(Math.max(...horizontal) - minimumX, Math.max(...vertical) - minimumY) / side;
  const buckets = new Map<number, {row: number; score: number}[]>();
  for (const [row, [centerX, centerY]] of centers.entries()) {
    const gridX = width === 0 ? 0 : (centerX - minimumX) / width;
    const gridY = width === 0 ? 0 : (centerY - minimumY) / width;
    const cellX = Math.min(side - 1, Math.floor(gridX));
    const cellY = Math.min(side - 1, Math.floor(gridY));
    const score = (gridX - cellX - 0.5) ** 2 + (gridY - cellY - 0.5) ** 2;
    // Enumerate the six grid bits from fine to coarse, alternating x and y.
    const bits = [
      cellX % 2,
      cellY % 2,
      Math.floor(cellX / 2) % 2,
      Math.floor(cellY / 2) % 2,
      Math.floor(cellX / 4),
      Math.floor(cellY / 4)
    ];
    const key = bits.reduce((word, bit) => word * 2 + bit, 0);
    const bucket = buckets.get(key) ?? [];
    bucket.push({row, score});
    buckets.set(key, bucket);
  }
  const orderedBuckets = [...buckets.keys()]
    .sort((left, right) => left - right)
    .map(key =>
      buckets.get(key)!.sort((left, right) => left.score - right.score || left.row - right.row)
    );
  const order: number[] = [];
  for (let layer = 0; order.length < rings.length; layer++) {
    for (const bucket of orderedBuckets) {
      if (bucket[layer]) order.push(bucket[layer].row);
    }
  }
  return order;
}

function analyticallyCollapse(ring: Ring, minimumArea: number, minimumWidth: number): Ring {
  const {area, center} = areaAndCenter(ring);
  if (area < minimumArea) return [center];
  // Line oracles use axis-aligned rectangles only. The inward wavefront advances at unit
  // speed; opposing short sides disappear after half the short dimension.
  const horizontal = ring.map(point => point[0]);
  const vertical = ring.map(point => point[1]);
  const width = Math.max(...horizontal) - Math.min(...horizontal);
  const height = Math.max(...vertical) - Math.min(...vertical);
  if (Math.min(width, height) >= minimumWidth) return ring;
  if (ring.length !== 4 || area !== width * height) {
    throw new Error('The analytic line oracle requires an axis-aligned rectangle');
  }
  if (width === height) {
    // All corners reach the center at once. The lower left corner has the first canonical arc.
    return [[Math.min(...horizontal), Math.min(...vertical)], center];
  }
  const halfRidge = Math.abs(width - height) / 2;
  return width > height
    ? [
        [center[0] - halfRidge, center[1]],
        [center[0] + halfRidge, center[1]]
      ]
    : [
        [center[0], center[1] - halfRidge],
        [center[0], center[1] + halfRidge]
      ];
}

export function generalizeOnCPU(
  input: readonly Ring[],
  mode: GPUMapGeneralizationMode,
  settings: GPUMapGeneralizationParameters
) {
  const rings = input.map(withoutClosure);
  const clearance = (settings.minimumSeparation ?? 0) * settings.targetScale;
  const original = (source: number): Feature => ({
    source,
    members: [source],
    kind: 3,
    geometry: rings[source]
  });
  let unresolvedCount = 0;
  const features: Feature[] = [];
  if (mode === 'typification') {
    const requested = Math.min(settings.targetFeatureCount ?? 1, rings.length);
    for (const row of typificationOrder(rings, requested)) {
      if (features.length === requested) break;
      if (features.every(feature => footprintGap(feature.geometry, rings[row]) > clearance)) {
        features.push(original(row));
      }
    }
    unresolvedCount = requested - features.length;
  } else if (mode === 'aggregation') {
    const groups = components(rings, (settings.aggregationDistance ?? 0) * settings.targetScale);
    const hulls = groups.map(group =>
      group.length > 1 ? convexHull(group.map(row => rings[row])) : undefined
    );
    for (const [index, group] of groups.entries()) {
      const hull = hulls[index];
      const conflict =
        hull &&
        (rings.some((ring, row) => !group.includes(row) && footprintGap(hull, ring) <= clearance) ||
          hulls.some(
            (other, otherIndex) =>
              otherIndex !== index && other && footprintGap(hull, other) <= clearance
          ));
      if (hull && !conflict) {
        features.push({source: Math.min(...group), members: group, kind: 3, geometry: hull});
      } else {
        features.push(...group.map(original));
        unresolvedCount += Number(Boolean(conflict));
      }
    }
  } else {
    for (const [row, ring] of rings.entries()) {
      const proposed = analyticallyCollapse(
        ring,
        (settings.minimumArea ?? 0) * settings.targetScale ** 2,
        (settings.minimumWidth ?? 0) * settings.targetScale
      );
      if (proposed === ring) {
        features.push(original(row));
      } else if (
        rings.some(
          (other, otherRow) =>
            otherRow !== row &&
            (footprintGap(ring, other) === 0 || footprintGap(proposed, other) <= clearance)
        )
      ) {
        features.push(original(row));
        unresolvedCount++;
      } else {
        features.push({source: row, members: [row], kind: proposed.length, geometry: proposed});
      }
    }
  }
  features.sort((left, right) => left.source - right.source);
  const representativeRows = rings.map(() => 0xffffffff);
  const geometryOffsets = [0];
  for (const [row, feature] of features.entries()) {
    for (const member of feature.members) representativeRows[member] = row;
    geometryOffsets.push(geometryOffsets[geometryOffsets.length - 1] + feature.geometry.length);
  }
  return {
    positions: features.flatMap(feature => feature.geometry.flat()),
    geometryOffsets,
    geometryTypes: features.map(feature => feature.kind),
    sourceFeatureRows: features.map(feature => feature.source),
    representativeRows,
    status: {
      count: features.length,
      requiredCount: features.length,
      overflow: 0,
      invalidCount: 0,
      unresolvedCount,
      approximation: 1,
      complete: Number(unresolvedCount === 0)
    }
  };
}
