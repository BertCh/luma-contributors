// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import type {GPULagrangianVortexBoundariesSettings} from '../../../src/raster-analysis/lagrangian-vortex/index';

type Position = readonly [number, number];
type OracleBand = {
  values: Float32Array;
  validity?: Uint32Array;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};
export type OracleSlice = {u: OracleBand; v: OracleBand};
export type OracleFixture = {
  grid: GPURasterMetadata;
  slices: OracleSlice[];
  temporalContext: GPUTemporalContext;
  maximumIterations: number;
  settings: GPULagrangianVortexBoundariesSettings;
};

function readBand(band: OracleBand, index: number): number {
  const raw = band.values[index];
  return band.validity?.[index] === 0 ||
    raw === Math.fround(band.noDataValue ?? NaN) ||
    !Number.isFinite(raw)
    ? NaN
    : raw * (band.scale ?? 1) + (band.offset ?? 0);
}

function interpolate(first: number, second: number, weight: number): number {
  return first + weight * (second - first);
}

/** Float64 reference. Trajectories march in world space and independently invert each sample. */
export function computeVortexReference(fixture: OracleFixture) {
  const {grid, slices, temporalContext, maximumIterations, settings} = fixture;
  const {width, height, pixelInterpretation} = grid;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const shift = pixelInterpretation === 'area' ? 0.5 : 0;
  const cellCount = width * height;
  const spacing = temporalContext.axis.kind === 'regular' ? Number(temporalContext.axis.step) : NaN;
  const snapshotFields = slices.map(({u, v}) => {
    const velocity = Array.from({length: cellCount}, (_, index): Position => {
      const horizontal = readBand(u, index);
      const vertical = readBand(v, index);
      return Number.isFinite(horizontal) && Number.isFinite(vertical)
        ? [horizontal, vertical]
        : [NaN, NaN];
    });
    const vorticity = velocity.map(([horizontal], index) => {
      if (!Number.isFinite(horizontal)) return NaN;
      const column = index % width;
      const row = Math.floor(index / width);
      const left = column === 0 ? index : index - 1;
      const right = column === width - 1 ? index : index + 1;
      const above = row === 0 ? index : index - width;
      const below = row === height - 1 ? index : index + width;
      const columnSpacing = right - left;
      const rowSpacing = (below - above) / width;
      const changeVAlongColumn = (velocity[right][1] - velocity[left][1]) / columnSpacing;
      const changeVAlongRow = (velocity[below][1] - velocity[above][1]) / rowSpacing;
      const changeUAlongColumn = (velocity[right][0] - velocity[left][0]) / columnSpacing;
      const changeUAlongRow = (velocity[below][0] - velocity[above][0]) / rowSpacing;
      return (
        (rowY * changeVAlongColumn -
          columnY * changeVAlongRow +
          rowX * changeUAlongColumn -
          columnX * changeUAlongRow) /
        determinant
      );
    });
    const valid = vorticity.filter(Number.isFinite);
    return {velocity, vorticity, mean: valid.reduce((sum, curl) => sum + curl, 0) / valid.length};
  });

  function inTime(time: number, read: (field: (typeof snapshotFields)[number]) => number) {
    const coordinate = Math.min(time / spacing, slices.length - 1);
    const nearest = Math.round(coordinate);
    const snapshot =
      Math.abs(nearest - coordinate) <= 4 * Number.EPSILON * coordinate ? nearest : coordinate;
    const lower = Math.floor(snapshot);
    const fraction = snapshot - lower;
    const first = read(snapshotFields[lower]);
    return fraction === 0 ? first : interpolate(first, read(snapshotFields[lower + 1]), fraction);
  }

  function pixelPosition([x, y]: Position): Position {
    const relativeX = x - originX;
    const relativeY = y - originY;
    // Snap reconstructed cell centres and footprint edges within float64 rounding noise.
    const snap = (value: number) =>
      Math.abs(value - Math.round(value)) < 1e-12 ? Math.round(value) : value;
    return [
      snap((rowY * relativeX - rowX * relativeY) / determinant - shift),
      snap((columnX * relativeY - columnY * relativeX) / determinant - shift)
    ];
  }

  function bilinear([column, row]: Position, read: (index: number) => number): number {
    if (column < -0.5 || column >= width - 0.5 || row < -0.5 || row >= height - 0.5) return NaN;
    const clampedColumn = Math.max(0, Math.min(width - 1, column));
    const clampedRow = Math.max(0, Math.min(height - 1, row));
    const left = Math.floor(clampedColumn);
    const top = Math.floor(clampedRow);
    const right = Math.min(width - 1, left + 1);
    const bottom = Math.min(height - 1, top + 1);
    const topValue = interpolate(
      read(top * width + left),
      read(top * width + right),
      clampedColumn - left
    );
    const bottomValue = interpolate(
      read(bottom * width + left),
      read(bottom * width + right),
      clampedColumn - left
    );
    return interpolate(topValue, bottomValue, clampedRow - top);
  }

  function velocityAt(position: Position, time: number): Position {
    const pixel = pixelPosition(position);
    return [
      inTime(time, field => bilinear(pixel, index => field.velocity[index][0])),
      inTime(time, field => bilinear(pixel, index => field.velocity[index][1]))
    ];
  }

  const {startTime, duration, timeStep, minimumLagrangianDeviation = 0} = settings;
  const stopTime = startTime + duration;
  const intervals: {start: number; middle: number; end: number; step: number}[] = [];
  let requestedIntervals = 0;
  for (let index = 0; index + 1 < slices.length; index++) {
    const start = Math.max(startTime, index * spacing);
    const end = Math.min(stopTime, (index + 1) * spacing);
    const span = end - start;
    if (span <= 0) continue;
    const ratio = span / timeStep;
    const count = Math.max(1, Math.ceil(ratio - 4 * Number.EPSILON * ratio));
    const step = span / count;
    requestedIntervals += count;
    for (let interval = 0; interval < count && intervals.length < maximumIterations; interval++) {
      intervals.push({
        start: start + interval * step,
        middle: start + (interval + 0.5) * step,
        end: interval + 1 === count ? end : start + (interval + 1) * step,
        step
      });
    }
  }
  const completed = new Uint32Array(cellCount);
  const meanVorticity = snapshotFields.map(snapshot => snapshot.mean);
  const ivd = Array.from({length: cellCount}, (_, index) =>
    Math.abs(
      inTime(startTime, snapshot => snapshot.vorticity[index]) -
        inTime(startTime, snapshot => snapshot.mean)
    )
  );
  const lavd = ivd.map((value, index) => {
    if (!Number.isFinite(value)) return NaN;
    const seedColumn = (index % width) + shift;
    const seedRow = Math.floor(index / width) + shift;
    let position: Position = [
      originX + columnX * seedColumn + rowX * seedRow,
      originY + columnY * seedColumn + rowY * seedRow
    ];
    let integral = 0;
    for (const {start: time, middle: middleTime, end, step} of intervals) {
      const first = velocityAt(position, time);
      if (!first.every(Number.isFinite)) return NaN;
      const midpoint: Position = [
        position[0] + (step * first[0]) / 2,
        position[1] + (step * first[1]) / 2
      ];
      const middle = velocityAt(midpoint, middleTime);
      const middlePixel = pixelPosition(midpoint);
      const curl = inTime(middleTime, field =>
        bilinear(middlePixel, cell => field.vorticity[cell])
      );
      const mean = inTime(middleTime, field => field.mean);
      position = [position[0] + step * middle[0], position[1] + step * middle[1]];
      if (
        !middle.every(Number.isFinite) ||
        !velocityAt(position, end).every(Number.isFinite) ||
        !Number.isFinite(curl) ||
        !Number.isFinite(mean)
      )
        return NaN;
      integral += step * Math.abs(curl - mean);
      completed[index]++;
    }
    return integral;
  });
  const iterationCount = completed.reduce((best, count) => Math.max(best, count), 0);
  const usableSeed = lavd.some(Number.isFinite);
  const converged = usableSeed && iterationCount === requestedIntervals;
  const centres: number[] = [];
  if (converged) {
    for (let row = 1; row < height - 1; row++) {
      for (let column = 1; column < width - 1; column++) {
        const index = row * width + column;
        const peak = lavd[index];
        const neighbours = [
          index - width - 1,
          index - width,
          index - width + 1,
          index - 1,
          index + 1,
          index + width - 1,
          index + width,
          index + width + 1
        ];
        if (
          peak > minimumLagrangianDeviation &&
          neighbours.every(neighbour => peak > lavd[neighbour])
        ) {
          centres.push(index);
        }
      }
    }
  }
  return {
    meanVorticity,
    ivd,
    lavd,
    centres,
    ivdValidity: ivd.map(value => Number(Number.isFinite(value))),
    validity: lavd.map(value => Number(Number.isFinite(value))),
    status: {
      iterationCount,
      converged: Number(converged),
      iterationLimitReached: Number(usableSeed && iterationCount < requestedIntervals),
      approximation: 1
    }
  };
}

export const REGULAR_SECONDS: GPUTemporalContext = {
  unit: 'second',
  epoch: 0n,
  encoding: 'float32-relative',
  axis: {kind: 'regular', step: 1}
};

export function centeredGrid(
  width: number,
  height: number,
  axes: readonly [number, number, number, number] = [1, 0, 0, -1]
): GPURasterMetadata {
  const [columnX, rowX, columnY, rowY] = axes;
  return {
    width,
    height,
    pixelInterpretation: 'area',
    affine: [
      columnX,
      rowX,
      -(columnX * width + rowX * height) / 2,
      columnY,
      rowY,
      -(columnY * width + rowY * height) / 2
    ]
  };
}

export function sampleVelocity(
  grid: GPURasterMetadata,
  field: (x: number, y: number) => Position
): OracleSlice {
  const {width, height, pixelInterpretation} = grid;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const valuesU = new Float32Array(width * height);
  const valuesV = new Float32Array(width * height);
  const shift = pixelInterpretation === 'area' ? 0.5 : 0;
  for (let index = 0; index < valuesU.length; index++) {
    const column = (index % width) + shift;
    const row = Math.floor(index / width) + shift;
    const velocity = field(
      originX + columnX * column + rowX * row,
      originY + columnY * column + rowY * row
    );
    valuesU[index] = velocity[0];
    valuesV[index] = velocity[1];
  }
  return {u: {values: valuesU}, v: {values: valuesV}};
}

export function makeRotationPatch(): OracleFixture {
  const grid = centeredGrid(25, 25, [1, 0.25, 0.5, -1]);
  const snapshot = sampleVelocity(grid, (x, y) => {
    const radius = Math.hypot(x, y);
    const angularVelocity = 0.25 * Math.max(0, Math.min(1, (7 - radius) / 3));
    return [-angularVelocity * y, angularVelocity * x];
  });
  return {
    grid,
    slices: [snapshot, snapshot],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 32,
    settings: {startTime: 0, duration: 1, timeStep: 0.125, minimumLagrangianDeviation: 1}
  };
}

export function makeTimeVaryingShear(): OracleFixture {
  const grid = centeredGrid(5, 9);
  const slices = [0.25, -0.5, 0.75].map((linear, index) =>
    sampleVelocity(grid, x => [0, linear * x + (index === 1 ? -0.125 : 0.125) * x * x])
  );
  return {
    grid,
    slices,
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 32,
    settings: {startTime: 0.25, duration: 1.5, timeStep: 1 / 16, minimumLagrangianDeviation: 1}
  };
}

export function makeTranslatingShear(): OracleFixture {
  const grid = centeredGrid(7, 7);
  const slice = sampleVelocity(grid, x => [0.5, 0.125 * x * x]);
  return {
    grid,
    slices: [slice, slice],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 16,
    settings: {startTime: 0, duration: 1, timeStep: 0.125, minimumLagrangianDeviation: 1}
  };
}

export function makeLambOseen(): OracleFixture {
  const grid = centeredGrid(25, 25, [0.25, 0, 0, -0.25]);
  const slice = sampleVelocity(grid, (x, y) => {
    const squaredRadius = x * x + y * y;
    const angularVelocity =
      squaredRadius === 0 ? 0.5 : (-0.5 * Math.expm1(-squaredRadius)) / squaredRadius;
    return [-y * angularVelocity, x * angularVelocity];
  });
  return {
    grid,
    slices: [slice, slice],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 32,
    settings: {startTime: 0, duration: 1, timeStep: 0.125, minimumLagrangianDeviation: 0.2}
  };
}

export function makeDoubleGyre(): OracleFixture {
  const grid = {
    width: 41,
    height: 21,
    pixelInterpretation: 'point',
    affine: [0.05, 0, 0, 0, -0.05, 1]
  } as const satisfies GPURasterMetadata;
  const slices = [0, 1, 2].map(time =>
    sampleVelocity(grid, (x, y) => {
      const deformation = 0.15 * Math.sin((2 * Math.PI * time) / 10);
      const warped = x + deformation * x * (x - 2);
      const derivative = 1 + 2 * deformation * (x - 1);
      return [
        -0.1 * Math.PI * Math.sin(Math.PI * warped) * Math.cos(Math.PI * y),
        0.1 * Math.PI * Math.cos(Math.PI * warped) * Math.sin(Math.PI * y) * derivative
      ];
    })
  );
  return {
    grid,
    slices,
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 32,
    settings: {startTime: 0, duration: 2, timeStep: 0.125, minimumLagrangianDeviation: 1}
  };
}

export function makeMissingSnapshot(): OracleFixture {
  const grid = centeredGrid(5, 5);
  const still = sampleVelocity(grid, () => [0, 0]);
  const missing = {...still, v: {...still.v, validity: new Uint32Array(25)}};
  return {
    grid,
    slices: [still, missing, still, still, still],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 1,
    settings: {startTime: 0, duration: 4, timeStep: 4}
  };
}

export function makeReversingPatch(): OracleFixture {
  const fixture = makeRotationPatch();
  const [first] = fixture.slices;
  const reversed = {
    u: {values: first.u.values.map(value => -value)},
    v: {values: first.v.values.map(value => -value)}
  };
  return {...fixture, slices: [first, reversed], settings: {...fixture.settings, timeStep: 1}};
}

export function makeLargeUniformCurl(): OracleFixture {
  const grid: GPURasterMetadata = {
    width: 3,
    height: 2,
    pixelInterpretation: 'point',
    affine: [1, 0, 0, 0, 1, 0]
  };
  return makeInstantaneousFixture(
    grid,
    sampleVelocity(grid, x => [0, 2 ** 127 * (x - 1)])
  );
}

export function makeInstantaneousFixture(
  grid: GPURasterMetadata,
  slice: OracleSlice
): OracleFixture {
  return {
    grid,
    slices: [slice, slice],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 0,
    settings: {startTime: 0, duration: 0, timeStep: 1}
  };
}

export function makeDecimalNoData(): OracleFixture {
  const grid = centeredGrid(5, 5);
  const slice = sampleVelocity(grid, x => [0, 0.125 * x * x]);
  slice.v.values[14] = 0.1;
  slice.v.noDataValue = 0.1;
  slice.v.scale = 2;
  slice.v.offset = 1;
  return {
    grid,
    slices: [slice, slice],
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 0,
    settings: {startTime: 0, duration: 0, timeStep: 1}
  };
}
