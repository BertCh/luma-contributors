// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type VelocityBand = {
  values: Float32Array;
  validity?: Uint32Array;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

type VelocitySlice = {horizontal: VelocityBand; vertical: VelocityBand};
type Point = [number, number];

/** Fixed-size test scene. The oracle uses binary64 arithmetic and samples world velocities. */
export type FootprintScene = {
  width: number;
  height: number;
  affine?: readonly [number, number, number, number, number, number];
  velocitySlices: readonly VelocitySlice[];
  release:
    | {kind: 'cells'; receptorCells: Uint32Array}
    | {kind: 'mask'; mask: Uint32Array; particleCount: number};
  maximumSteps: number;
  timeStep: number;
  sliceSpacing?: number;
  releaseTime?: number;
};

export const IDENTITY_AFFINE = [1, 0, 0, 0, 1, 0] as const;

// The reference uses independent binary64 intersections and the published time resolution.
const TIME_QUANTA = 65536;
const MAXIMUM_CELLS_PER_STEP = 256;

export function footprintSettings(scene: FootprintScene) {
  return {
    affine: scene.affine ?? IDENTITY_AFFINE,
    sliceSpacing: scene.sliceSpacing ?? 1,
    releaseTime: scene.releaseTime,
    timeStep: scene.timeStep
  };
}

export function translatedSlowScene(): FootprintScene {
  return {
    width: 65_536,
    height: 1,
    maximumSteps: 1024,
    timeStep: 1,
    velocitySlices: [uniformSlice(65_536, 1, 1 / 1024)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(32_768)}
  };
}

export function interiorBoundaryScene(): FootprintScene {
  return {
    width: 1,
    height: 1,
    maximumSteps: 0,
    timeStep: 1,
    velocitySlices: [0, 0, 0, 0, NaN].map(speed => uniformSlice(1, 1, speed)),
    release: {kind: 'cells', receptorCells: Uint32Array.of(0)},
    sliceSpacing: 12_000_002,
    releaseTime: 36_000_006
  };
}

export function crossingScene(): FootprintScene {
  return {
    width: 3,
    height: 1,
    maximumSteps: 1,
    timeStep: 1,
    velocitySlices: [uniformSlice(3, 1, 2)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(2)}
  };
}

export function missingChordSupportScene(): FootprintScene {
  const velocity = uniformSlice(12, 1, 8);
  velocity.horizontal.validity = new Uint32Array(12).fill(1);
  velocity.horizontal.validity[8] = 0;
  return {
    ...crossingScene(),
    width: 12,
    velocitySlices: [velocity],
    release: {kind: 'cells', receptorCells: Uint32Array.of(10)}
  };
}

export function roundedFaceLandingScene(maximumSteps: number, secondMovement = 0): FootprintScene {
  return {
    ...crossingScene(),
    width: 1,
    maximumSteps,
    sliceSpacing: 0.5,
    releaseTime: 2,
    release: {kind: 'cells', receptorCells: Uint32Array.of(0)},
    velocitySlices: [0, -secondMovement, 0, -(0.5 - 2 ** -25), 0].map(speed =>
      uniformSlice(1, 1, speed)
    )
  };
}

export function faceAlignedChordScene(): FootprintScene {
  return {
    ...crossingScene(),
    width: 802,
    maximumSteps: 2,
    velocitySlices: [uniformSlice(802, 1, 255.5)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(800)}
  };
}

export function overflowScene(): FootprintScene {
  return {
    width: 3,
    height: 1,
    maximumSteps: 1,
    timeStep: 1024,
    velocitySlices: [uniformSlice(3, 1, 2 ** 120)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(2)}
  };
}

export function minimumStepScene(): FootprintScene {
  const velocity = uniformSlice(4, 1, 0);
  velocity.horizontal.values[2] = 2 ** 125;
  return {
    width: 4,
    height: 1,
    maximumSteps: 1,
    timeStep: 2 ** -125,
    velocitySlices: [velocity],
    release: {kind: 'cells', receptorCells: Uint32Array.of(2)}
  };
}

export function uniformSlice(
  width: number,
  height: number,
  horizontal: number,
  vertical = 0
): VelocitySlice {
  return {
    horizontal: {values: new Float32Array(width * height).fill(horizontal)},
    vertical: {values: new Float32Array(width * height).fill(vertical)}
  };
}

export function uniformScene(): FootprintScene {
  return {
    width: 6,
    height: 2,
    velocitySlices: [uniformSlice(6, 2, 1)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(4, 4, 5)},
    maximumSteps: 3,
    timeStep: 1
  };
}

export function timeSlicedScene(): FootprintScene {
  return {
    width: 10,
    height: 1,
    velocitySlices: [0.125, 1.125, 2.125].map(speed => uniformSlice(10, 1, speed)),
    release: {kind: 'cells', receptorCells: Uint32Array.of(7)},
    maximumSteps: 3,
    timeStep: 1,
    releaseTime: 4,
    sliceSpacing: 2
  };
}

export function rotationScene(): FootprintScene {
  const size = 33;
  const center = 16.5;
  const angularSpeed = 0.16;
  const velocity = uniformSlice(size, size, 0);
  for (let index = 0; index < size * size; index++) {
    const column = index % size;
    const row = Math.floor(index / size);
    velocity.horizontal.values[index] = -angularSpeed * (row + 0.5 - center);
    velocity.vertical.values[index] = angularSpeed * (column + 0.5 - center);
  }
  return {
    width: size,
    height: size,
    velocitySlices: [velocity],
    release: {kind: 'cells', receptorCells: Uint32Array.of(16 * size + 24)},
    maximumSteps: 40,
    timeStep: 0.25
  };
}

export function escapeScene(): FootprintScene {
  return {
    width: 6,
    height: 1,
    velocitySlices: [uniformSlice(6, 1, 1)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(0, 2, 6)},
    maximumSteps: 4,
    timeStep: 1
  };
}

export function shearedScene(): FootprintScene {
  return {
    width: 2,
    height: 4,
    affine: [0, 2, 1e12, -1, 1, -1e12],
    velocitySlices: [uniformSlice(2, 4, -2, -1)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(1)},
    maximumSteps: 2,
    timeStep: 1
  };
}

function readBand(band: VelocityBand, index: number): number {
  const raw = band.values[index];
  if (
    !Number.isFinite(raw) ||
    band.validity?.[index] === 0 ||
    raw === Math.fround(band.noDataValue ?? NaN)
  ) {
    return NaN;
  }
  return raw * (band.scale ?? 1) + (band.offset ?? 0);
}

function sampleBand(band: VelocityBand, width: number, height: number, position: Point): number {
  const centerColumn = Math.max(0, Math.min(width - 1, position[0] - 0.5));
  const centerRow = Math.max(0, Math.min(height - 1, position[1] - 0.5));
  const column = Math.floor(centerColumn);
  const row = Math.floor(centerRow);
  const columnIndices = [column, Math.min(column + 1, width - 1)];
  const rowIndices = [row, Math.min(row + 1, height - 1)];
  const columnWeights = [1 - (centerColumn - column), centerColumn - column];
  const rowWeights = [1 - (centerRow - row), centerRow - row];
  let speed = 0;
  for (const [rowOffset, rowIndex] of rowIndices.entries()) {
    for (const [columnOffset, columnIndex] of columnIndices.entries()) {
      speed +=
        readBand(band, rowIndex * width + columnIndex) *
        rowWeights[rowOffset] *
        columnWeights[columnOffset];
    }
  }
  return speed;
}

function makePixelVelocity(scene: FootprintScene) {
  const [columnX, rowX, , columnY, rowY] = scene.affine ?? IDENTITY_AFFINE;
  const determinant = columnX * rowY - rowX * columnY;
  const {width, height, velocitySlices, sliceSpacing = 1} = scene;
  const sliceTimes = velocitySlices.map((_, index) =>
    Math.fround(index * Math.fround(sliceSpacing))
  );
  return (position: Point, time: number, roundTime = true): Point => {
    if (roundTime) time = Math.fround(time);
    const upper = sliceTimes.findIndex(sliceTime => sliceTime >= time);
    const firstIndex =
      upper < 0
        ? sliceTimes.length - 1
        : upper === 0 || time === sliceTimes[upper]
          ? upper
          : upper - 1;
    const interpolate = upper > firstIndex;
    const sample = (component: keyof VelocitySlice) => {
      const first = sampleBand(velocitySlices[firstIndex][component], width, height, position);
      if (!interpolate) return first;
      const fraction =
        (time - sliceTimes[firstIndex]) / (sliceTimes[upper] - sliceTimes[firstIndex]);
      const second = sampleBand(velocitySlices[upper][component], width, height, position);
      return first * (1 - fraction) + second * fraction;
    };
    const horizontal = sample('horizontal');
    const vertical = sample('vertical');
    return [
      (rowY * horizontal - rowX * vertical) / determinant,
      (columnX * vertical - columnY * horizontal) / determinant
    ];
  };
}

export function computeFootprintReference(
  scene: FootprintScene,
  recordEndpoint?: (
    particle: number,
    seed: number,
    endpoint: number | 'outside' | 'unknown'
  ) => void
) {
  const {width, height, release, maximumSteps} = scene;
  const timeStep = Math.fround(scene.timeStep);
  const releaseTime = Math.fround(scene.releaseTime ?? 0);
  const cellCount = width * height;
  const visits = new Uint32Array(cellCount);
  const dwell = new Float64Array(cellCount);
  const firstQuanta = new Float64Array(cellCount).fill(Infinity);
  const status = {
    particleCount: 0,
    escapedCount: 0,
    invalidCount: 0,
    stepCount: 0,
    unresolvedCount: 0,
    complete: 0,
    approximation: 1
  };
  const cellAt = ([column, row]: Point) =>
    column >= 0 && column < width && row >= 0 && row < height
      ? Math.floor(row) * width + Math.floor(column)
      : -1;
  const selected =
    release.kind === 'mask'
      ? Array.from(release.mask.keys()).filter(cell => release.mask[cell] !== 0)
      : [];
  const seeds =
    release.kind === 'cells'
      ? release.receptorCells
      : selected.length
        ? Uint32Array.from(
            {length: release.particleCount},
            (_, particle) => selected[particle % selected.length]
          )
        : [];
  const sampleVelocity = makePixelVelocity(scene);
  const visit = (cell: number, step: number) => {
    visits[cell]++;
    firstQuanta[cell] = Math.min(firstQuanta[cell], step * TIME_QUANTA);
  };

  // Sort the grid faces, cell centers and slice times, then classify each interval at its midpoint.
  // This does not use the shader's incremental cell walker or its bounded displacement.
  const accumulate = (start: Point, end: Point, step: number, fraction: number) => {
    const planeTimes = new Set([0, 1]);
    const stepTime = releaseTime - step * timeStep;
    const duration = fraction * timeStep;
    for (let slice = 0; slice < scene.velocitySlices.length; slice++) {
      const sliceTime = Math.fround(slice * Math.fround(scene.sliceSpacing ?? 1));
      const intersection = (stepTime - sliceTime) / duration;
      if (intersection > 0 && intersection < 1) planeTimes.add(intersection);
    }
    for (const [axis, extent] of [width, height].entries()) {
      const delta = end[axis] - start[axis];
      if (delta === 0) continue;
      const firstPlane = Math.max(0, Math.ceil(2 * Math.min(start[axis], end[axis]))) / 2;
      const lastPlane = Math.min(extent, Math.floor(2 * Math.max(start[axis], end[axis])) / 2);
      for (let plane = firstPlane; plane <= lastPlane; plane += 0.5) {
        const time = (plane - start[axis]) / delta;
        if (time > 0 && time < 1) planeTimes.add(time);
      }
    }
    const times = [...planeTimes].sort((first, second) => first - second);
    let previousCell = -1;
    let cellIntervals = 0;
    for (let interval = 1; interval < times.length; interval++) {
      const entry = times[interval - 1];
      const exit = times[interval];
      const middle = (entry + exit) / 2;
      const samplePoint: Point = [
        start[0] + middle * (end[0] - start[0]),
        start[1] + middle * (end[1] - start[1])
      ];
      const cell = cellAt(samplePoint);
      if (cell < 0) break;
      if (cell !== previousCell) {
        cellIntervals++;
        previousCell = cell;
      }
      if (cellIntervals > MAXIMUM_CELLS_PER_STEP) return 'unresolved';
      if (
        !sampleVelocity(samplePoint, stepTime - middle * duration, false).every(Number.isFinite)
      ) {
        return 'invalid';
      }
      const entryQuanta = Math.round(entry * fraction * TIME_QUANTA);
      const exitQuanta = Math.round(exit * fraction * TIME_QUANTA);
      dwell[cell] += exitQuanta - entryQuanta;
      firstQuanta[cell] = Math.min(firstQuanta[cell], step * TIME_QUANTA + entryQuanta);
    }
    return 'resolved';
  };

  const recordChordResult = (result: ReturnType<typeof accumulate>, exitsGrid: boolean) => {
    if (exitsGrid && result !== 'invalid') status.escapedCount++;
    if (result === 'invalid') status.invalidCount++;
    if (result === 'unresolved') status.unresolvedCount++;
  };

  for (const [particle, seed] of seeds.entries()) {
    if (seed >= cellCount) {
      status.invalidCount++;
      continue;
    }
    status.particleCount++;
    let point: Point = [(seed % width) + 0.5, Math.floor(seed / width) + 0.5];
    let speed = sampleVelocity(point, releaseTime);
    if (!speed.every(Number.isFinite)) {
      status.invalidCount++;
      recordEndpoint?.(particle, seed, 'unknown');
      continue;
    }
    visit(seed, 0);
    let endpoint: number | 'outside' | 'unknown' = maximumSteps === 0 ? seed : 'unknown';
    for (let step = 0; step < maximumSteps; step++) {
      status.stepCount = Math.max(status.stepCount, step + 1);
      const midpoint: Point = [
        point[0] - (timeStep * speed[0]) / 2,
        point[1] - (timeStep * speed[1]) / 2
      ];
      if (cellAt(midpoint) < 0) {
        const chord = accumulate(point, midpoint, step, 0.5);
        recordChordResult(chord, true);
        if (chord === 'resolved') endpoint = 'outside';
        break;
      }
      const middleSpeed = sampleVelocity(midpoint, releaseTime - (step + 0.5) * timeStep);
      if (!middleSpeed.every(Number.isFinite)) {
        status.invalidCount++;
        break;
      }
      const landing: Point = [
        point[0] - timeStep * middleSpeed[0],
        point[1] - timeStep * middleSpeed[1]
      ];
      const landingCell = cellAt(landing);
      const chord = accumulate(point, landing, step, 1);
      recordChordResult(chord, landingCell < 0);
      if (landingCell < 0 && chord === 'resolved') endpoint = 'outside';
      if (landingCell < 0 || chord !== 'resolved') break;
      speed = sampleVelocity(landing, releaseTime - (step + 1) * timeStep);
      if (!speed.every(Number.isFinite)) {
        status.invalidCount++;
        break;
      }
      visit(landingCell, step + 1);
      point = landing;
      if (step + 1 === maximumSteps) endpoint = landingCell;
    }
    recordEndpoint?.(particle, seed, endpoint);
  }
  status.complete = Number(
    status.particleCount > 0 && status.invalidCount === 0 && status.unresolvedCount === 0
  );
  const divisor = Math.max(1, status.particleCount);
  return {
    dwellTime: Float32Array.from(dwell, quanta => (quanta / TIME_QUANTA) * timeStep),
    sensitivity: Float32Array.from(dwell, quanta => ((quanta / TIME_QUANTA) * timeStep) / divisor),
    visitDensity: Float32Array.from(visits, count => count / divisor),
    firstArrivalTime: Float32Array.from(firstQuanta, quanta =>
      Number.isFinite(quanta) ? (quanta / TIME_QUANTA) * timeStep : NaN
    ),
    status
  };
}
