// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS as STATUS
} from '../../../src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters';
import type {FieldRaster} from '../../../src/raster-analysis/vector-field-common/vector-field-sampling';

type Position = [number, number];
type Polynomial = [number, number, number];

export type ReferenceField = FieldRaster & {validity?: Uint32Array};

export type ReferenceInput = {
  field: ReferenceField;
  endField?: ReferenceField;
  seeds: Float32Array;
  parameters: Float32Array;
  maximumSteps: number;
};

type Path = [Polynomial, Polynomial];

function evaluatePolynomial(coefficients: readonly number[], fraction: number): number {
  return coefficients.reduceRight((value, coefficient) => value * fraction + coefficient, 0);
}

/** Isolate real roots by partitioning on the derivative roots and bisecting monotone pieces. */
function findRoots(coefficients: readonly number[], end: number): number[] {
  let degree = coefficients.length - 1;
  while (degree >= 0 && coefficients[degree] === 0) {
    degree--;
  }
  if (degree < 1) {
    return [];
  }
  if (degree === 1) {
    const root = -coefficients[0] / coefficients[1];
    return root > 0 && root < end ? [root] : [];
  }
  const derivative = coefficients.slice(1, degree + 1).map((value, index) => value * (index + 1));
  const cuts = [...findRoots(derivative, end), end];
  let start = 0;
  let startValue = coefficients[0];
  const roots: number[] = [];
  for (const cut of cuts) {
    const cutValue = evaluatePolynomial(coefficients, cut);
    if (cutValue === 0 && cut !== end) {
      roots.push(cut);
    } else if (startValue * cutValue < 0) {
      let lower = start;
      let upper = cut;
      for (let iteration = 0; iteration < 52; iteration++) {
        const midpoint = (lower + upper) / 2;
        if (Math.sign(evaluatePolynomial(coefficients, midpoint)) === Math.sign(startValue)) {
          lower = midpoint;
        } else {
          upper = midpoint;
        }
      }
      roots.push((lower + upper) / 2);
    }
    start = cut;
    startValue = cutValue;
  }
  return roots;
}

function evaluatePath(path: Path, fraction: number): Position {
  return [evaluatePolynomial(path[0], fraction), evaluatePolynomial(path[1], fraction)];
}

function getPassage(center: Path, neighbour: Path, threshold: number): number | undefined {
  const [x, y] = neighbour.map((axis, index) =>
    axis.map((coefficient, power) => coefficient - center[index][power])
  );
  const extrema = findRoots(
    [
      x[0] * x[1] + y[0] * y[1],
      x[1] ** 2 + y[1] ** 2 + 2 * (x[0] * x[2] + y[0] * y[2]),
      3 * (x[1] * x[2] + y[1] * y[2]),
      2 * (x[2] ** 2 + y[2] ** 2)
    ],
    1
  );
  const distance = (fraction: number) =>
    Math.hypot(evaluatePolynomial(x, fraction), evaluatePolynomial(y, fraction));
  let lower = 0;
  for (const cut of [...extrema, 1]) {
    if (distance(cut) < threshold) {
      lower = cut;
      continue;
    }
    let upper = cut;
    for (let iteration = 0; iteration < 52; iteration++) {
      const middle = (lower + upper) / 2;
      if (distance(middle) >= threshold) {
        upper = middle;
      } else {
        lower = middle;
      }
    }
    return upper;
  }
  return undefined;
}

function readFieldCorner(field: ReferenceField, column: number, row: number): Position | undefined {
  const index = row * field.width + column;
  const velocity: Position = [field.velocities[2 * index], field.velocities[2 * index + 1]];
  return field.validity?.[index] !== 0 && velocity.every(Number.isFinite) ? velocity : undefined;
}

/**
 * Float64 test oracle. It integrates absolute positions, locates extrema of squared separation,
 * and checks swept footprints on intervals delimited by exact spatial quadratics crossing grid
 * boundaries. It does not use the GPU's relative-coordinate or Bezier enclosure logic.
 */
export function computeFiniteSizeLyapunovExponentReference({
  field,
  endField,
  seeds,
  parameters,
  maximumSteps
}: ReferenceInput): {fsle: Float32Array; status: Uint32Array} {
  const fsle = new Float32Array(seeds.length / 2).fill(Number.NaN);
  const status = new Uint32Array(seeds.length / 2);
  const [originX, originY, cellWidth, cellHeight, initialSeparation, ratio, budget, duration] =
    parameters;
  const separation = Math.fround(initialSeparation * ratio);
  if (
    ![originX, originY, cellWidth, cellHeight, initialSeparation, ratio, separation, budget].every(
      Number.isFinite
    ) ||
    Math.abs(cellWidth) < FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL ||
    Math.abs(cellHeight) < FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL ||
    initialSeparation < FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL ||
    ratio <= 1 ||
    separation <= initialSeparation ||
    budget < 0 ||
    (budget > 0 && budget / maximumSteps < FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL) ||
    (endField && (!Number.isFinite(duration) || duration < FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL))
  ) {
    return {fsle, status: status.fill(STATUS.invalidParameters)};
  }
  const origins = [originX, originY];
  const cellSizes = [cellWidth, cellHeight];
  const dimensions = [field.width, field.height];

  function sampleSnapshot(snapshot: ReferenceField, position: Position): Position | undefined {
    const local = position.map(
      (coordinate, axis) => (coordinate - origins[axis]) / cellSizes[axis]
    );
    if (
      !local.every(
        (coordinate, axis) =>
          Number.isFinite(coordinate) && coordinate >= 0 && coordinate < dimensions[axis]
      )
    ) {
      return undefined;
    }
    const [gridX, gridY] = local.map((coordinate, axis) =>
      Math.max(0, Math.min(coordinate - 0.5, dimensions[axis] - 1))
    );
    const column = Math.floor(gridX);
    const row = Math.floor(gridY);
    const nextColumn = Math.min(column + 1, field.width - 1);
    const nextRow = Math.min(row + 1, field.height - 1);
    const bottomLeft = readFieldCorner(snapshot, column, row);
    const bottomRight = readFieldCorner(snapshot, nextColumn, row);
    const topLeft = readFieldCorner(snapshot, column, nextRow);
    const topRight = readFieldCorner(snapshot, nextColumn, nextRow);
    if (!bottomLeft || !bottomRight || !topLeft || !topRight) {
      return undefined;
    }
    const interpolate = (component: 0 | 1): number => {
      const bottom =
        bottomLeft[component] + (bottomRight[component] - bottomLeft[component]) * (gridX - column);
      const top =
        topLeft[component] + (topRight[component] - topLeft[component]) * (gridX - column);
      return bottom + (top - bottom) * (gridY - row);
    };
    return [interpolate(0), interpolate(1)];
  }

  function sampleVelocity(position: Position, time: number): Position | undefined {
    const first = sampleSnapshot(field, position);
    if (!first || !endField) {
      return first;
    }
    const second = sampleSnapshot(endField, position);
    if (!second) {
      return undefined;
    }
    const weight = Math.min(time, duration) / duration;
    return [first[0] + weight * (second[0] - first[0]), first[1] + weight * (second[1] - first[1])];
  }

  function getPaths(positions: Position[], startTime: number, step: number): Path[] | undefined {
    const paths: Path[] = [];
    for (const [x, y] of positions) {
      const initial = sampleVelocity([x, y], startTime);
      if (!initial) {
        return undefined;
      }
      const middle = sampleVelocity(
        [x + (step * initial[0]) / 2, y + (step * initial[1]) / 2],
        startTime + step / 2
      );
      if (!middle) {
        return undefined;
      }
      paths.push([
        [x, step * initial[0], step * (middle[0] - initial[0])],
        [y, step * initial[1], step * (middle[1] - initial[1])]
      ]);
    }
    return paths;
  }

  function hasSweptExit(path: Path, until: number): boolean {
    const cuts = [0, until];
    for (const [axis, [constant, linear, square]] of path.entries()) {
      if (linear === 0 && square === 0) {
        continue;
      }
      // Footprint corners switch at texel centres. The outer edges test geometric domain exit.
      for (let boundary = -1; boundary <= dimensions[axis]; boundary++) {
        const gridCoordinate =
          boundary === -1 ? 0 : boundary === dimensions[axis] ? boundary : boundary + 0.5;
        const coordinate = origins[axis] + gridCoordinate * cellSizes[axis];
        cuts.push(...findRoots([constant - coordinate, linear, square], until));
      }
    }
    cuts.sort((left, right) => left - right);
    let previous = 0;
    for (const cut of cuts) {
      if (
        !sampleVelocity(evaluatePath(path, (previous + cut) / 2), 0) ||
        !sampleVelocity(evaluatePath(path, cut), 0)
      ) {
        return true;
      }
      previous = cut;
    }
    return false;
  }

  for (let seed = 0; seed < status.length; seed++) {
    const x = seeds[2 * seed];
    const y = seeds[2 * seed + 1];
    let positions: Position[] = [
      [x, y],
      [x - initialSeparation, y],
      [x + initialSeparation, y],
      [x, y - initialSeparation],
      [x, y + initialSeparation]
    ];
    const available = positions.map(([x, y]) => [Math.fround(x), Math.fround(y)] as Position);
    if (available.some(position => !sampleVelocity(position, 0))) {
      status[seed] = STATUS.leftDomain;
      continue;
    }
    if (
      available.slice(1).some(([neighbourX, neighbourY]) => {
        const distance = Math.hypot(neighbourX - x, neighbourY - y);
        return distance === 0 || distance >= separation;
      })
    ) {
      status[seed] = STATUS.numericalFailure;
      continue;
    }

    status[seed] = STATUS.timeLimitReached;
    if (budget === 0) {
      continue;
    }
    trace: for (let step = 0; step < maximumSteps; step++) {
      let time = (step / maximumSteps) * budget;
      const end = ((step + 1) / maximumSteps) * budget;
      const nextBoundary = () => (endField && time < duration && duration < end ? duration : end);
      let boundary = nextBoundary();
      for (let trials = 0; time < end; trials++) {
        if (trials >= 64 || boundary <= time) {
          status[seed] = STATUS.numericalFailure;
          break trace;
        }
        const interval = boundary - time;
        const paths = getPaths(positions, time, interval);
        if (!paths) {
          boundary = time + interval / 2;
          continue;
        }
        const passage = Math.min(
          ...paths.slice(1).map(path => getPassage(paths[0], path, separation) ?? Infinity)
        );
        if (paths.some(path => hasSweptExit(path, Math.min(1, passage)))) {
          status[seed] = STATUS.leftDomain;
          break trace;
        }
        if (passage !== Infinity) {
          const exponent = Math.fround(Math.log(ratio) / (time + interval * passage));
          status[seed] = STATUS.numericalFailure;
          if (Number.isFinite(exponent) && exponent > 0) {
            status[seed] = STATUS.reached;
            fsle[seed] = exponent;
          }
          break trace;
        }
        positions = paths.map(path => evaluatePath(path, 1));
        time = boundary;
        boundary = nextBoundary();
      }
    }
  }
  return {fsle, status};
}

export function makeVelocityGrid(
  width: number,
  height: number,
  [originX, originY, cellWidth, cellHeight]: Float32Array | readonly number[],
  velocity: (x: number, y: number) => Position
): ReferenceField {
  const velocities = new Float32Array(width * height * 2);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const x = originX + (column + 0.5) * cellWidth;
      const y = originY + (row + 0.5) * cellHeight;
      velocities.set(velocity(x, y), (row * width + column) * 2);
    }
  }
  return {width, height, velocities};
}

/** Frozen double gyre from Shadden, Lekien and Marsden (2005), equations 71–76, epsilon = 0. */
export function doubleGyreVelocity(x: number, y: number): Position {
  const amplitude = 0.1 * Math.PI;
  return [
    -amplitude * Math.sin(Math.PI * x) * Math.cos(Math.PI * y),
    amplitude * Math.cos(Math.PI * x) * Math.sin(Math.PI * y)
  ];
}

export function createDoubleGyreFixture(): Omit<ReferenceInput, 'parameters'> {
  return {
    field: makeVelocityGrid(96, 48, [0, 1, 1 / 48, -1 / 48], doubleGyreVelocity),
    seeds: Float32Array.of(0.75, 0.18, 1, 0.18, 1.25, 0.18),
    maximumSteps: 96
  };
}
