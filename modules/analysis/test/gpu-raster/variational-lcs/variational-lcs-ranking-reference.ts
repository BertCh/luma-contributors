// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {orientSignExact} from '../../gpu-spatial-analysis/segment-intersection/exact-geometry-reference';
import {computeLCSReference, makeLCSFixture, type LCSFixture} from './variational-lcs-reference';

type Point = readonly [number, number];

export type RankingCurve = {
  seedRow: number;
  points: readonly Point[];
  normalStretchSquared: readonly number[];
};

function getExactCurveCorners(points: readonly Point[]): Point[] {
  const corners: Point[] = [];
  for (const [x, y] of points) {
    const point = [Math.fround(x), Math.fround(y)] as const;
    while (corners.length > 1) {
      const start = corners[corners.length - 2];
      const middle = corners[corners.length - 1];
      if (
        middle[0] < Math.min(start[0], point[0]) ||
        middle[0] > Math.max(start[0], point[0]) ||
        middle[1] < Math.min(start[1], point[1]) ||
        middle[1] > Math.max(start[1], point[1]) ||
        orientSignExact(start, middle, point) !== 0
      )
        break;
      corners.pop();
    }
    corners.push(point);
  }
  return corners;
}

/** Exhaustive binary64 distance oracle over both sets of normalized arc-length breakpoints. */
export function getCurveDistance(first: readonly Point[], second: readonly Point[]): number {
  function parameterize(points: readonly Point[]) {
    const cumulative = [0];
    for (let vertex = 1; vertex < points.length; vertex++) {
      const [x, y] = points[vertex];
      const [previousX, previousY] = points[vertex - 1];
      cumulative.push(cumulative[vertex - 1] + Math.hypot(x - previousX, y - previousY));
    }
    const total = cumulative[cumulative.length - 1];
    return {points, breakpoints: cumulative.map(value => value / total)};
  }
  function evaluate(curve: ReturnType<typeof parameterize>, time: number): Point {
    const {points, breakpoints} = curve;
    const upper = breakpoints.findIndex(breakpoint => breakpoint >= time);
    if (breakpoints[upper] === time) return points[upper];
    const lower = upper - 1;
    const fraction = (time - breakpoints[lower]) / (breakpoints[upper] - breakpoints[lower]);
    return [
      points[lower][0] + fraction * (points[upper][0] - points[lower][0]),
      points[lower][1] + fraction * (points[upper][1] - points[lower][1])
    ];
  }
  const firstCurve = parameterize(first);
  const firstCorners = getExactCurveCorners(first);
  const maximumSeparation = (oriented: readonly Point[]) => {
    const secondCorners = getExactCurveCorners(oriented);
    if (
      firstCorners.length === secondCorners.length &&
      firstCorners.every(
        ([x, y], corner) => x === secondCorners[corner][0] && y === secondCorners[corner][1]
      )
    )
      return 0;
    const secondCurve = parameterize(oriented);
    const breakpoints = [...firstCurve.breakpoints, ...secondCurve.breakpoints];
    return Math.max(
      ...breakpoints.map(time => {
        const [firstX, firstY] = evaluate(firstCurve, time);
        const [secondX, secondY] = evaluate(secondCurve, time);
        return Math.hypot(firstX - secondX, firstY - secondY);
      })
    );
  };
  return Math.min(maximumSeparation(second), maximumSeparation([...second].reverse()));
}

export function rankLCSCurvesOnCPU(curves: readonly RankingCurve[], distanceTolerance: number) {
  const scored = curves.map(curve => ({...curve, score: Math.min(...curve.normalStretchSquared)}));
  scored.sort(
    (first, second) =>
      Math.fround(second.score) - Math.fround(first.score) || first.seedRow - second.seedRow
  );
  const representatives: typeof scored = [];
  for (const curve of scored) {
    if (
      representatives.every(
        earlier => getCurveDistance(curve.points, earlier.points) > distanceTolerance
      )
    ) {
      representatives.push(curve);
    }
  }
  return representatives;
}

/** Use the independent tensor-line oracle for each seed so completion is known before ranking. */
export function computeLCSRankingReference(fixture: LCSFixture, distanceTolerance: number) {
  const curves: RankingCurve[] = [];
  let unresolvedCount = 0;
  let iterationLimitReached = 0;
  const {grid, seeds, settings} = fixture;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const [localX, localY] = settings.localOrigin ?? [0, 0];
  const centerShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const determinant = columnX * rowY - rowX * columnY;

  for (let seedRow = 0; seedRow < seeds.length / 2; seedRow++) {
    const {lines, cells, status} = computeLCSReference({
      ...fixture,
      seeds: seeds.subarray(2 * seedRow, 2 * seedRow + 2)
    });
    unresolvedCount += status.unresolvedCount;
    iterationLimitReached |= status.iterationLimitReached;
    if (status.complete === 0 || lines.length === 0) continue;
    const {points} = lines[0];
    const normalStretchSquared = points.map(([x, y]) => {
      const relativeX = x - originX + localX;
      const relativeY = y - originY + localY;
      const column = Math.max(
        2,
        Math.min(grid.width - 3, (rowY * relativeX - rowX * relativeY) / determinant - centerShift)
      );
      const row = Math.max(
        2,
        Math.min(
          grid.height - 3,
          (columnX * relativeY - columnY * relativeX) / determinant - centerShift
        )
      );
      const columns = [...new Set([Math.floor(column), Math.ceil(column)])];
      const rows = [...new Set([Math.floor(row), Math.ceil(row)])];
      return rows.reduce(
        (total, sampleRow) =>
          total +
          columns.reduce(
            (sum, sampleColumn) =>
              sum +
              (1 - Math.abs(column - sampleColumn)) *
                (1 - Math.abs(row - sampleRow)) *
                cells[sampleRow * grid.width + sampleColumn].larger,
            0
          ),
        0
      );
    });
    if (normalStretchSquared.some(value => !Number.isFinite(value) || value <= 1)) {
      unresolvedCount++;
      continue;
    }
    curves.push({seedRow, points, normalStretchSquared});
  }
  return {
    representatives: rankLCSCurvesOnCPU(curves, distanceTolerance),
    unresolvedCount,
    iterationLimitReached
  };
}

/** The center differences give stretch factors 3 and 4 at columns 4 and 10. */
export function makeLCSParallelRankingFixture(): LCSFixture {
  const width = 15;
  const height = 9;
  const xDerivative = [1, 1, 1, 2, 3, 2, 1, 1, 1, 2, 4, 2, 1, 1, 1];
  const endpointX = [0, 1];
  for (let column = 1; column < width - 1; column++) {
    endpointX[column + 1] = endpointX[column - 1] + 2 * xDerivative[column];
  }
  const endpoints = new Float32Array(2 * width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      endpoints.set([endpointX[column], row / 2], 2 * (row * width + column));
    }
  }
  return {
    grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
    endpoints,
    validity: new Uint32Array(width * height).fill(1),
    seeds: Float32Array.of(4, 4, 4, 4, 4, 4.5, 10, 4, 10, 4, 4.125, 4),
    settings: {stepLength: 0.5, normalGradientTolerance: 0.51},
    maximumIterations: 12
  };
}

/** The origin is a saddle with map eigenvalues 3 and 1/2. Stretch varies along its ridge. */
export function makeLCSSaddleRankingFixture(): LCSFixture {
  return {
    ...makeLCSFixture('tangential-gradient'),
    seeds: Float32Array.of(0, 0, 0, 1.5, 0, -0.25, 0, 0),
    maximumIterations: 12
  };
}
