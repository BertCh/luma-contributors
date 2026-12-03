// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point3 = readonly [number, number, number];
type Axis = 0 | 1 | 2;

export type Rectangle = {
  minimum: Point3;
  maximum: Point3;
  axis: Axis;
};

export const GRID = {origin: [7, -4, 11], cellSize: 2, dimensions: [2, 2, 2]} as const;
export const ISOVALUE = 0.4;
export const PRIMARY_OPACITIES = [0.45, 0.45] as const;
export const SECONDARY_OPACITIES = [0.65] as const;

function pointFrom(start: Point3, map: (coordinate: number, axis: Axis) => number): Point3 {
  return [map(start[0], 0), map(start[1], 1), map(start[2], 2)];
}

/** Place a unit-sigma axis at the first face and the other two axes midway across the cube. */
export function getGaussianFixture(axis: Axis) {
  return {
    center: pointFrom(
      GRID.origin,
      (origin, coordinate) => origin + (coordinate === axis ? GRID.cellSize / 2 : GRID.cellSize)
    ),
    scales: pointFrom(GRID.origin, (_, coordinate) =>
      coordinate === axis ? GRID.cellSize / 2 : GRID.cellSize
    )
  };
}

/**
 * Closed-form oracle independent of marching cubes and nearest-triangle search. The four density
 * values on a cube face are identical by reflection symmetry. With the density level bracketed
 * between the faces, the interpolated polygon must be the rectangle parallel to both faces.
 */
export function referenceRectangle(
  axis: Axis,
  opacities: readonly number[],
  isovalue = ISOVALUE
): Rectangle | undefined {
  const opacity = opacities.reduce((sum, value) => sum + Math.fround(value), 0);
  // Normalized tangential displacements are ±0.5 on both faces. Along the short axis they
  // are 0 and 2 on the two faces. Both Mahalanobis lengths are below 3.
  const firstDensity = opacity * Math.exp(-0.25);
  const lastDensity = opacity * Math.exp(-2.25);
  if (isovalue <= lastDensity || isovalue > firstDensity) return undefined;
  const firstCentre = pointFrom(GRID.origin, origin => origin + GRID.cellSize / 2);
  const lastCentre = pointFrom(firstCentre, center => center + GRID.cellSize);
  const crossing =
    firstCentre[axis] + (GRID.cellSize * (firstDensity - isovalue)) / (firstDensity - lastDensity);
  return {
    axis,
    minimum: pointFrom(firstCentre, (center, coordinate) =>
      coordinate === axis ? crossing : center
    ),
    maximum: pointFrom(lastCentre, (center, coordinate) =>
      coordinate === axis ? crossing : center
    )
  };
}

export function referenceArea({axis, minimum, maximum}: Rectangle): number {
  return pointFrom(maximum, (upper, coordinate) =>
    coordinate === axis ? 1 : upper - minimum[coordinate]
  ).reduce((area, width) => area * width, 1);
}

export function referencePointDistance(point: Point3, {minimum, maximum}: Rectangle): number {
  return Math.hypot(
    ...pointFrom(point, (value, axis) => Math.max(minimum[axis] - value, value - maximum[axis], 0))
  );
}

export function referenceSegmentDistance(start: Point3, end: Point3, rectangle: Rectangle): number {
  // Distance squared to an axis-aligned rectangle is a convex piecewise quadratic in the
  // segment parameter. Its pieces change at intersections with an axis bound.
  const {minimum, maximum} = rectangle;
  const delta = pointFrom(end, (value, axis) => value - start[axis]);
  const events = [0, 1];
  for (const axis of [0, 1, 2] as const) {
    if (delta[axis] === 0) continue;
    for (const bound of [minimum[axis], maximum[axis]]) {
      const event = (bound - start[axis]) / delta[axis];
      if (event > 0 && event < 1) events.push(event);
    }
  }
  events.sort((first, second) => first - second);
  let best = Infinity;
  const evaluate = (parameter: number) =>
    referencePointDistance(
      pointFrom(start, (value, axis) => value + parameter * delta[axis]),
      rectangle
    );
  for (let interval = 1; interval < events.length; interval++) {
    const lower = events[interval - 1];
    const upper = events[interval];
    const middle = (lower + upper) / 2;
    let linear = 0;
    let quadratic = 0;
    for (const axis of [0, 1, 2] as const) {
      const value = start[axis] + delta[axis] * middle;
      if (value > maximum[axis] || value < minimum[axis]) {
        const bound = value > maximum[axis] ? maximum[axis] : minimum[axis];
        linear += (start[axis] - bound) * delta[axis];
        quadratic += delta[axis] ** 2;
      }
    }
    const nearest =
      quadratic === 0 ? middle : Math.max(lower, Math.min(upper, -linear / quadratic));
    best = Math.min(best, evaluate(nearest));
  }
  return best;
}

export function referencePlaneDistance(
  origin: Point3,
  normal: Point3,
  rectangle: Rectangle
): number {
  const length = Math.hypot(...normal);
  if (!Number.isFinite(length) || length === 0) return NaN;
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(index =>
    pointFrom(
      origin,
      (value, axis) =>
        ((((index & (1 << axis)) === 0 ? rectangle.minimum[axis] : rectangle.maximum[axis]) -
          value) *
          normal[axis]) /
        length
    ).reduce((sum, contribution) => sum + contribution, 0)
  );
  return Math.max(0, Math.min(...corners), -Math.max(...corners));
}

export function referenceComparison(first: Rectangle, second: Rectangle): number {
  return Math.hypot(
    ...pointFrom(first.minimum, (lower, axis) =>
      Math.max(0, lower - second.maximum[axis], second.minimum[axis] - first.maximum[axis])
    )
  );
}

export function referenceSignedField(rectangle: Rectangle): number[] {
  const result: number[] = [];
  for (const layer of [0, 1]) {
    for (const row of [0, 1]) {
      for (const column of [0, 1]) {
        const indices = [column, row, layer];
        const center = pointFrom(
          GRID.origin,
          (origin, axis) => origin + GRID.cellSize * (indices[axis] + 0.5)
        );
        const magnitude = referencePointDistance(center, rectangle);
        result.push(indices[rectangle.axis] === 0 && magnitude > 0 ? -magnitude : magnitude);
      }
    }
  }
  return result;
}

/** A single-corner marching-cubes triangle is a translated, reflected simplex. */
export function referenceCornerTriangleDistance(
  point: Point3,
  corner: Point3,
  edgeDirection: -1 | 1,
  intercept: number | Point3
): number {
  const relative = pointFrom(point, (value, axis) => (value - corner[axis]) * edgeDirection);
  const weights = pointFrom(
    corner,
    (_, axis) => 1 / (typeof intercept === 'number' ? intercept : intercept[axis])
  );
  // Orthogonal projection onto q >= 0, dot(weights, q) = 1. A coordinate becomes
  // inactive when the shared multiplier reaches relative[axis] / weights[axis].
  const breakpoints = pointFrom(relative, (value, axis) => value / weights[axis]);
  const decreasing: Axis[] = [0, 1, 2];
  decreasing.sort((first, second) => breakpoints[second] - breakpoints[first]);
  let weightedSum = 0;
  let squaredWeights = 0;
  let multiplier = 0;
  for (const [index, axis] of decreasing.entries()) {
    const weight = weights[axis];
    weightedSum += relative[axis] * weight;
    squaredWeights += weight ** 2;
    multiplier = (weightedSum - 1) / squaredWeights;
    if (index + 1 === decreasing.length || multiplier >= breakpoints[decreasing[index + 1]]) break;
  }
  return Math.hypot(
    ...relative.map((value, axis) => value - Math.max(0, value - multiplier * weights[axis]))
  );
}
