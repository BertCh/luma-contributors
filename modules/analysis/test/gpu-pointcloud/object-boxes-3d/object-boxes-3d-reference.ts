// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number, number];

type FitOptions = {
  up?: Point;
  lowerPercentile?: number;
  upperPercentile?: number;
  invalidFractionThreshold?: number;
  minimumPointCount?: number;
  minimumExtent?: number;
};

export type ReferenceBox = {
  center?: Point;
  size?: Point;
  yaw?: number;
  up: Point;
  supportPixelCount: number;
  status: 'ok' | 'partial' | 'tooFewPoints' | 'degenerate';
  touchesBorder: boolean;
  invalidFractionExceeded: boolean;
  occupied: boolean;
  confidence: number;
};

export function cross(first: Point, second: Point): Point {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

export function getCameraBasis(direction: Point) {
  const length = Math.hypot(...direction);
  const up: Point = [direction[0] / length, direction[1] / length, direction[2] / length];
  const seed: Point = Math.abs(up[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0];
  const perpendicular = cross(up, seed);
  const perpendicularLength = Math.hypot(...perpendicular);
  const across: Point = [
    perpendicular[0] / perpendicularLength,
    perpendicular[1] / perpendicularLength,
    perpendicular[2] / perpendicularLength
  ];
  return {up, reference: cross(across, up), across};
}

/**
 * Binary64 oracle. Exhausts all pairs of distinct projected coordinates. This includes every
 * hull-edge orientation without constructing a hull, and is suited to the small test inputs.
 */
export function fitReferenceBox(
  grid: {width: number; height: number},
  labels: Uint32Array,
  pointMap: Float32Array,
  validity: Uint32Array,
  object: number,
  options: FitOptions = {}
): ReferenceBox {
  const {up, reference, across} = getCameraBasis(options.up ?? [0, -1, 0]);
  const points: Point[] = [];
  let labeled = 0;
  let touchesBorder = false;
  for (const [pixel, label] of labels.entries()) {
    if (label !== object) continue;
    labeled++;
    const column = pixel % grid.width;
    const row = Math.floor(pixel / grid.width);
    touchesBorder ||=
      column === 0 || column === grid.width - 1 || row === 0 || row === grid.height - 1;
    const firstWord = pixel * 3;
    const cameraPoint: Point = [
      pointMap[firstWord],
      pointMap[firstWord + 1],
      pointMap[firstWord + 2]
    ];
    if (
      validity[pixel] &&
      cameraPoint.every(value => Number.isFinite(value) && Math.abs(value) <= 2 ** 20)
    ) {
      points.push([dot(cameraPoint, reference), dot(cameraPoint, across), dot(cameraPoint, up)]);
    }
  }
  const supportPixelCount = points.length;
  // A 24-bit significand times the bounded pixel count is exact in binary64.
  const invalidFractionExceeded =
    labeled - supportPixelCount > Math.fround(options.invalidFractionThreshold ?? 0.25) * labeled;
  const result = {
    up,
    supportPixelCount,
    touchesBorder,
    invalidFractionExceeded,
    occupied: labeled > 0,
    confidence: 0
  };
  const minimumPointCount = options.minimumPointCount ?? 4;
  if (supportPixelCount < minimumPointCount) return {...result, status: 'tooFewPoints'};

  const lowerRank = Math.floor(
    Math.fround(options.lowerPercentile ?? 0.02) * (supportPixelCount - 1)
  );
  const upperRank = Math.ceil(
    Math.fround(options.upperPercentile ?? 0.98) * (supportPixelCount - 1)
  );
  const intervals = [0, 1, 2].map(axis => {
    const ordered = points.map(point => point[axis]).sort((first, second) => first - second);
    return [ordered[lowerRank], ordered[upperRank]];
  });
  const retained = points.filter(point =>
    point.every((value, axis) => intervals[axis][0] <= value && value <= intervals[axis][1])
  );
  if (retained.length < minimumPointCount) return {...result, status: 'tooFewPoints'};
  const footprint = retained.filter(
    (point, index) =>
      retained.findIndex(other => other[0] === point[0] && other[1] === point[1]) === index
  );

  let bestArea = Infinity;
  let bestYaw = 0;
  let bestSize: Point = [0, 0, 0];
  let bestMidpoint = [0, 0];
  const heights = retained.map(point => point[2]);
  const lowHeight = Math.min(...heights);
  const highHeight = Math.max(...heights);
  for (const [firstIndex, first] of footprint.entries()) {
    for (const second of footprint.slice(firstIndex + 1)) {
      const differenceX = second[0] - first[0];
      const differenceZ = second[1] - first[1];
      const length = Math.hypot(differenceX, differenceZ);
      let headingX = differenceX / length;
      let headingZ = differenceZ / length;
      const boundsAt = (axisX: number, axisZ: number) => {
        const along = footprint.map(point => point[0] * axisX + point[1] * axisZ);
        const perpendicular = footprint.map(point => -point[0] * axisZ + point[1] * axisX);
        return [
          Math.min(...along),
          Math.max(...along),
          Math.min(...perpendicular),
          Math.max(...perpendicular)
        ];
      };
      const trial = boundsAt(headingX, headingZ);
      const width = trial[1] - trial[0];
      const depth = trial[3] - trial[2];
      const nearSquare = Math.abs(width - depth) <= 8e-7 * Math.max(width, depth);
      if (nearSquare ? Math.abs(headingZ) > Math.abs(headingX) : depth > width) {
        [headingX, headingZ] = [-headingZ, headingX];
      }
      if (headingX < 0 || (headingX === 0 && headingZ > 0)) {
        headingX = -headingX;
        headingZ = -headingZ;
      }
      const yaw = Math.atan2(headingZ, headingX);
      const [lowAlong, highAlong, lowAcross, highAcross] = boundsAt(headingX, headingZ);
      const area = width * depth;
      if (Number.isFinite(bestArea)) {
        const tolerance = 32 * Number.EPSILON * Math.max(area, bestArea);
        if (area > bestArea + tolerance) continue;
        if (
          Math.abs(area - bestArea) <= tolerance &&
          (Math.abs(yaw) > Math.abs(bestYaw) ||
            (Math.abs(yaw) === Math.abs(bestYaw) && yaw >= bestYaw))
        )
          continue;
      }
      bestArea = area;
      bestYaw = yaw;
      bestSize = [highAlong - lowAlong, highHeight - lowHeight, highAcross - lowAcross];
      bestMidpoint = [(lowAlong + highAlong) / 2, (lowAcross + highAcross) / 2];
    }
  }
  if (bestSize.some(extent => extent < (options.minimumExtent ?? 1e-5))) {
    return {...result, status: 'degenerate'};
  }
  const midpointX = bestMidpoint[0] * Math.cos(bestYaw) - bestMidpoint[1] * Math.sin(bestYaw);
  const midpointZ = bestMidpoint[0] * Math.sin(bestYaw) + bestMidpoint[1] * Math.cos(bestYaw);
  const centerCoordinate = (axis: number) =>
    reference[axis] * midpointX +
    across[axis] * midpointZ +
    (up[axis] * (lowHeight + highHeight)) / 2;
  const center: Point = [centerCoordinate(0), centerCoordinate(1), centerCoordinate(2)];
  return {
    ...result,
    center,
    size: bestSize,
    yaw: bestYaw,
    confidence: (retained.length / labeled) * (touchesBorder ? 0.5 : 1),
    status: touchesBorder || invalidFractionExceeded ? 'partial' : 'ok'
  };
}
