// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUResidenceTimeSettings} from '../../../src/raster-analysis/residence-time/residence-time-parameters';

type Vector = readonly [number, number];
type Cubic = readonly [constant: number, linear: number, quadratic: number, cubic: number];

export type ResidenceTimeReferenceInput = GPUResidenceTimeSettings & {
  grid: GPURasterMetadata;
  maximumIterations: number;
  velocitiesStart: Float32Array;
  startValidity?: Uint32Array;
  velocitiesEnd?: Float32Array;
  endValidity?: Uint32Array;
  mask: Uint32Array;
  maskValidity?: Uint32Array;
  maskNoDataValue?: number;
  sourceRegions?: Uint32Array;
  sourceValidity?: Uint32Array;
  sourceNoDataValue?: number;
};

const NO_REGION = 0xffffffff;
const MAXIMUM_VISITS = 128;
const NOT_A_SEED = {
  residenceTime: NaN,
  exposureTime: NaN,
  validity: 0,
  censored: 0,
  iterationCount: 0,
  iterationLimitReached: 0,
  traversalLimitReached: 0,
  originRegionId: NO_REGION
};

/** Binary64 oracle. Sorts the cubic path's axis intersections and classifies each interval midpoint. */
export function computeResidenceTimeReference(input: ResidenceTimeReferenceInput) {
  const {width, height, affine} = input.grid;
  const [columnX, rowX, , columnY, rowY] = affine;
  const determinant = columnX * rowY - rowX * columnY;
  const magnitude = Math.abs(input.timeStep);
  const stepRatio = input.timeHorizon / magnitude;
  const nearest = Math.round(stepRatio);
  const nominalStepCount =
    nearest > 0 && Math.abs(stepRatio - nearest) <= 4 * Number.EPSILON * stepRatio
      ? nearest
      : Math.ceil(stepRatio);
  const direction = Math.sign(input.timeStep);
  const releaseTime = input.startTime ?? 0;
  const firstSliceOffset = input.sliceTimes ? input.sliceTimes[0] - releaseTime : 0;
  const lastSliceOffset = input.sliceTimes ? input.sliceTimes[1] - releaseTime : 1;
  const sliceStops = input.velocitiesEnd
    ? [direction * firstSliceOffset, direction * lastSliceOffset]
    : [];

  function getCell([column, row]: Vector): number {
    if (column < 0 || column >= width || row < 0 || row >= height) return -1;
    return Math.floor(row) * width + Math.floor(column);
  }

  function getMembership(cell: number): number | undefined {
    if (cell < 0) return 0;
    if (input.maskValidity?.[cell] === 0 || input.mask[cell] === input.maskNoDataValue)
      return undefined;
    return Number(input.mask[cell] !== 0);
  }

  function getSource(cell: number, current: number): number {
    if (direction > 0 || cell < 0 || current !== NO_REGION || input.sourceValidity?.[cell] === 0)
      return current;
    const label = input.sourceRegions?.[cell];
    return label === undefined || label === input.sourceNoDataValue ? NO_REGION : label;
  }

  function sampleSlice(
    [column, row]: Vector,
    field: Float32Array,
    validity: Uint32Array | undefined
  ): Vector | undefined {
    const gridColumn = Math.max(0, Math.min(width - 1, column - 0.5));
    const gridRow = Math.max(0, Math.min(height - 1, row - 0.5));
    const lowerColumn = Math.floor(gridColumn);
    const lowerRow = Math.floor(gridRow);
    const upperColumn = Math.min(lowerColumn + 1, width - 1);
    const upperRow = Math.min(lowerRow + 1, height - 1);
    const columnWeight = gridColumn - lowerColumn;
    const rowWeight = gridRow - lowerRow;
    const samples = [
      [lowerRow * width + lowerColumn, (1 - columnWeight) * (1 - rowWeight)],
      [lowerRow * width + upperColumn, columnWeight * (1 - rowWeight)],
      [upperRow * width + lowerColumn, (1 - columnWeight) * rowWeight],
      [upperRow * width + upperColumn, columnWeight * rowWeight]
    ];
    const sum = [0, 0];
    for (const [cell, weight] of samples) {
      const worldX = field[cell * 2];
      const worldY = field[cell * 2 + 1];
      if (validity?.[cell] === 0 || !Number.isFinite(worldX) || !Number.isFinite(worldY))
        return undefined;
      sum[0] += weight * worldX;
      sum[1] += weight * worldY;
    }
    return [sum[0], sum[1]];
  }

  function velocity(position: Vector, timeSinceRelease: number): Vector | undefined {
    const weight = input.velocitiesEnd
      ? Math.min(
          1,
          Math.max(0, (timeSinceRelease - firstSliceOffset) / (lastSliceOffset - firstSliceOffset))
        )
      : 0;
    const start =
      weight < 1 ? sampleSlice(position, input.velocitiesStart, input.startValidity) : [0, 0];
    const end =
      weight > 0 && input.velocitiesEnd
        ? sampleSlice(position, input.velocitiesEnd, input.endValidity)
        : [0, 0];
    if (!start || !end) return undefined;
    const worldX = (1 - weight) * start[0] + weight * end[0];
    const worldY = (1 - weight) * start[1] + weight * end[1];
    return [
      (rowY * worldX - rowX * worldY) / determinant,
      (columnX * worldY - columnY * worldX) / determinant
    ];
  }

  function integrateStep(
    position: Vector,
    time: number,
    duration: number
  ): {curve: [Cubic, Cubic]; retryAtBoundary?: never} | {curve?: never; retryAtBoundary: boolean} {
    const advance = (slope: Vector, scale: number): Vector => [
      position[0] + scale * slope[0],
      position[1] + scale * slope[1]
    ];
    const first = velocity(position, time);
    if (!first) return {retryAtBoundary: getCell(position) < 0};
    const secondPosition = advance(first, duration / 2);
    const second = velocity(secondPosition, time + duration / 2);
    if (!second) return {retryAtBoundary: getCell(secondPosition) < 0};
    const thirdPosition = advance(second, duration / 2);
    const third = velocity(thirdPosition, time + duration / 2);
    if (!third) return {retryAtBoundary: getCell(thirdPosition) < 0};
    const fourthPosition = advance(third, duration);
    const fourth = velocity(fourthPosition, time + duration);
    if (!fourth) return {retryAtBoundary: getCell(fourthPosition) < 0};
    const getAxis = (axis: 0 | 1): Cubic => {
      // Integrate the quadratic stage velocity, using the average of the two midpoint stages.
      const start = first[axis];
      const middle = (second[axis] + third[axis]) / 2;
      const end = fourth[axis];
      return [
        position[axis],
        duration * start,
        duration * (2 * middle - 1.5 * start - 0.5 * end),
        duration * (2 / 3) * (start + end - 2 * middle)
      ];
    };
    return {curve: [getAxis(0), getAxis(1)]};
  }

  function isOutsideOnPath(curve: readonly [Cubic, Cubic]): boolean {
    return curve.some((axis, index) =>
      [...getTurningTimes(axis), 1].some(fraction => {
        if (fraction <= 0 || fraction > 1) return false;
        const position = evaluateCurve(axis, fraction);
        return position < 0 || position > (index === 0 ? width : height);
      })
    );
  }

  return Array.from({length: width * height}, (_, seed) => {
    if (getMembership(seed) !== 1) return NOT_A_SEED;
    let position: Vector = [(seed % width) + 0.5, Math.floor(seed / width) + 0.5];
    let originRegionId = getSource(seed, NO_REGION);
    let exitTime: number | undefined;
    let exposureTime = 0;
    let elapsed = 0;
    let outsideField = false;
    let traversalLimitReached = false;
    let iterationCount = 0;
    let nominalStep = 0;
    while (
      iterationCount < input.maximumIterations &&
      elapsed < input.timeHorizon &&
      !outsideField &&
      !traversalLimitReached
    ) {
      const nominalEnd =
        nominalStep + 1 >= nominalStepCount ? input.timeHorizon : (nominalStep + 1) * magnitude;
      let nextElapsed = Math.min(nominalEnd, ...sliceStops.filter(stop => stop > elapsed));
      const trial = integrateStep(
        position,
        direction * elapsed,
        direction * (nextElapsed - elapsed)
      );
      let curve = trial.curve;
      if (trial.retryAtBoundary) {
        let lower = elapsed;
        let upper = nextElapsed;
        for (let retry = 0; retry < 24; retry++) {
          const candidateEnd = (lower + upper) / 2;
          if (candidateEnd <= lower || candidateEnd >= upper) break;
          const candidate = integrateStep(
            position,
            direction * elapsed,
            direction * (candidateEnd - elapsed)
          ).curve;
          if (!candidate) {
            upper = candidateEnd;
            continue;
          }
          curve = candidate;
          nextElapsed = candidateEnd;
          if (isOutsideOnPath(candidate)) break;
          lower = candidateEnd;
        }
      }
      const duration = nextElapsed - elapsed;
      if (!curve?.every(axis => axis.every(Number.isFinite)))
        return {...NOT_A_SEED, iterationCount};
      const fractions = getPathFractions(curve, [width, height]);
      const atFraction = (fraction: number): Vector => [
        evaluateCurve(curve[0], fraction),
        evaluateCurve(curve[1], fraction)
      ];
      let coveredFraction = 0;
      let visitCount = 0;
      let previousCell = -1;
      for (let interval = 0; interval < fractions.length - 1; interval++) {
        const start = fractions[interval];
        const end = fractions[interval + 1];
        const cell = getCell(atFraction((start + end) / 2));
        if (cell < 0) {
          exitTime ??= elapsed + duration * start;
          outsideField = true;
          break;
        }
        if (previousCell !== cell) {
          if (visitCount === MAXIMUM_VISITS) {
            traversalLimitReached = true;
            break;
          }
          previousCell = cell;
          visitCount++;
        }
        const membership = getMembership(cell);
        if (membership === undefined) return {...NOT_A_SEED, iterationCount};
        if (membership === 1) exposureTime += duration * (end - start);
        else exitTime ??= elapsed + duration * start;
        originRegionId = getSource(cell, originRegionId);
        coveredFraction = end;
      }
      position = atFraction(1);
      elapsed =
        outsideField || traversalLimitReached ? elapsed + duration * coveredFraction : nextElapsed;
      if (elapsed === nominalEnd) nominalStep++;
      iterationCount++;
    }
    return {
      residenceTime: exitTime ?? elapsed,
      exposureTime: exitTime === undefined ? elapsed : exposureTime,
      validity: 1,
      censored: Number(exitTime === undefined && !traversalLimitReached),
      iterationCount,
      iterationLimitReached: Number(
        !outsideField && !traversalLimitReached && elapsed < input.timeHorizon
      ),
      traversalLimitReached: Number(traversalLimitReached),
      originRegionId
    };
  });
}

function evaluateCurve(curve: Cubic, fraction: number, boundary = 0): number {
  const [initial, linear, quadratic, cubic] = curve;
  return initial - boundary + fraction * (linear + fraction * (quadratic + fraction * cubic));
}

function getTurningTimes([, linear, quadratic, cubic]: Cubic): number[] {
  if (cubic === 0) return quadratic === 0 ? [] : [-linear / (2 * quadratic)];
  const discriminant = quadratic * quadratic - 3 * cubic * linear;
  if (discriminant <= 0) return [];
  const radical = Math.sqrt(discriminant);
  return [(-quadratic - radical) / (3 * cubic), (-quadratic + radical) / (3 * cubic)];
}

function getPathFractions(curve: readonly [Cubic, Cubic], shape: Vector): number[] {
  const fractions = new Set([0, 1]);
  for (const axis of [0, 1] as const) {
    const component = curve[axis];
    const turningTimes = getTurningTimes(component)
      .filter(turn => turn > 0 && turn < 1)
      .sort((first, second) => first - second);
    const searchBounds = [0, ...turningTimes, 1];
    for (let interval = 0; interval < searchBounds.length - 1; interval++) {
      const start = searchBounds[interval];
      const end = searchBounds[interval + 1];
      const firstValue = evaluateCurve(component, start);
      const lastValue = evaluateCurve(component, end);
      const lower = Math.min(firstValue, lastValue);
      const upper = Math.max(firstValue, lastValue);
      const increasing = firstValue < lastValue;
      // Include integer-valued turns to let midpoint classification ignore isolated contacts.
      for (
        let boundary = Math.max(0, Math.ceil(lower));
        boundary <= Math.min(upper, shape[axis]);
        boundary++
      ) {
        if (lower === upper) break;
        if (firstValue === boundary) {
          fractions.add(start);
          continue;
        }
        if (lastValue === boundary) {
          fractions.add(end);
          continue;
        }
        if (component[2] === 0 && component[3] === 0) {
          fractions.add((boundary - component[0]) / component[1]);
          continue;
        }
        let left = start;
        let right = end;
        for (let search = 0; search < 48; search++) {
          const middle = (left + right) / 2;
          const residual = evaluateCurve(component, middle, boundary);
          if (residual === 0) {
            left = middle;
            right = middle;
            break;
          }
          if (residual < 0 === increasing) left = middle;
          else right = middle;
        }
        fractions.add((left + right) / 2);
      }
    }
  }
  return [...fractions].sort((first, second) => first - second);
}

/** Create row-major world velocities from a function of pixel-center coordinates. */
export function makeVelocityField(
  width: number,
  height: number,
  velocity: (column: number, row: number) => Vector
): Float32Array {
  return Float32Array.from(
    Array.from({length: width * height}, (_, cell) =>
      velocity((cell % width) + 0.5, Math.floor(cell / width) + 0.5)
    ).flat()
  );
}
