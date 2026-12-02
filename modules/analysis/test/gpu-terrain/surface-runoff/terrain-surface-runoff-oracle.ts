// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUTerrainSurfaceRunoffSettings} from '../../../src/gpu-terrain/surface-runoff';

const GRAVITY = 9.81;

export type RunoffOracleInput = Required<GPUTerrainSurfaceRunoffSettings> & {
  width: number;
  height: number;
  /** Ground column/row spacings per row. */
  spacing: readonly (readonly [number, number])[];
  elevation: readonly number[];
  rowFaceWidths?: readonly number[];
  mask?: readonly number[];
  rain?: readonly number[];
  manning?: readonly number[];
  infiltration?: readonly number[];
  depth: readonly number[];
  depthRemainder?: readonly number[];
  maximumDepth?: readonly number[];
  faceDischarge?: readonly number[];
  open?: boolean;
  fixed?: boolean;
  stepCount: number;
};

type Face = {
  /** Index of the cell on the negative/positive side, or -1 beyond the domain. */
  before: number;
  after: number;
  width: number;
  distance: number;
  axis: 0 | 1;
};

/**
 * Float64 finite-volume reference. Scatters signed discharge into adjacent cells while the GPU
 * gathers fluxes from the four faces of each cell. Caller-controlled pathological overflow is
 * tested against the GPU's float32 contract separately.
 */
export function computeSurfaceRunoff(input: RunoffOracleInput) {
  const {width, height, spacing, elevation, dryDepth, timeStep, courantFactor} = input;
  const cellCount = width * height;
  const validity = elevation.map((value, index) =>
    Number.isFinite(value) && (input.mask?.[index] ?? 1) !== 0 ? 1 : 0
  );
  const area = elevation.map((_, cell) => {
    const [columnSize, rowSize] = spacing[Math.floor(cell / width)];
    return columnSize * rowSize;
  });
  const faces: Face[] = [];
  for (let row = 0; row < height; row++) {
    const [columnSize, rowSize] = spacing[row];
    for (let edge = 0; edge <= width; edge++) {
      faces.push({
        before: edge === 0 ? -1 : row * width + edge - 1,
        after: edge === width ? -1 : row * width + edge,
        width: rowSize,
        distance: edge === 0 || edge === width ? columnSize / 2 : columnSize,
        axis: 0
      });
    }
  }
  for (let edge = 0; edge <= height; edge++) {
    const above = spacing[Math.max(0, edge - 1)];
    const below = spacing[Math.min(height - 1, edge)];
    const distance = (above[1] + below[1]) / (edge === 0 || edge === height ? 4 : 2);
    for (let column = 0; column < width; column++) {
      faces.push({
        before: edge === 0 ? -1 : (edge - 1) * width + column,
        after: edge === height ? -1 : edge * width + column,
        width: input.rowFaceWidths?.[edge] ?? (above[0] + below[0]) / 2,
        distance,
        axis: 1
      });
    }
  }
  const depth = input.depth.map((value, cell) => value + (input.depthRemainder?.[cell] ?? 0));
  const maximumDepth = Array.from(input.maximumDepth ?? new Array<number>(cellCount).fill(0));
  let faceDischarge = Array.from(input.faceDischarge ?? new Array<number>(faces.length).fill(0));
  const volume = () =>
    depth.reduce((sum, value, cell) => sum + (validity[cell] ? value * area[cell] : 0), 0);
  const firstVolume = volume();
  const minimumColumn = Math.min(...spacing.map(([columnSize]) => columnSize));
  const minimumRow = Math.min(...spacing.map(([, rowSize]) => rowSize));
  const combinedSpacing = 1 / Math.hypot(1 / minimumColumn, 1 / minimumRow);
  let simulatedTime = 0;
  let lastTimeStep = 0;
  let iterationCount = 0;
  let cflExceeded = 0;
  let rainIn = 0;
  let infiltrationLoss = 0;
  let outflow = 0;
  for (let step = 0; step < input.stepCount; step++) {
    const deepest = depth.reduce(
      (maximum, value, cell) => (validity[cell] ? Math.max(maximum, value) : maximum),
      0
    );
    const bound = (courantFactor * combinedSpacing) / Math.sqrt(GRAVITY * deepest);
    if (input.fixed && timeStep > bound) {
      cflExceeded = 1;
      break;
    }
    lastTimeStep = Math.min(timeStep, bound);
    const waterSurfaces = elevation.map((bed, cell) => bed + depth[cell]);
    const candidate = faces.map(({before, after, width: faceWidth, distance}, index) => {
      if (faceWidth === 0 || (before >= 0 && !validity[before]) || (after >= 0 && !validity[after]))
        return 0;
      if (!input.open && (before < 0 || after < 0)) return 0;
      const bedBefore = elevation[before < 0 ? after : before];
      const bedAfter = elevation[after < 0 ? before : after];
      const headBefore = before < 0 ? bedBefore : waterSurfaces[before];
      const headAfter = after < 0 ? bedAfter : waterSurfaces[after];
      const aboveSill = Math.max(headBefore, headAfter) - Math.max(bedBefore, bedAfter);
      if (aboveSill <= dryDepth) return 0;
      const roughness =
        (getRate(input.manning, before < 0 ? after : before, input.manningRoughness) +
          getRate(input.manning, after < 0 ? before : after, input.manningRoughness)) /
        2;
      const previous = faceDischarge[index] / faceWidth;
      const pressure = (GRAVITY * aboveSill * (headBefore - headAfter)) / distance;
      const friction = (GRAVITY * roughness ** 2 * Math.abs(previous)) / aboveSill ** (7 / 3);
      const discharge =
        faceWidth * ((previous + lastTimeStep * pressure) / (1 + lastTimeStep * friction));
      if (before < 0) return Math.min(0, discharge);
      if (after < 0) return Math.max(0, discharge);
      return discharge;
    });
    const water = depth.map((value, cell) => {
      if (!validity[cell]) return 0;
      const rain = lastTimeStep * getRate(input.rain, cell, input.rainfallRate);
      const infiltration = Math.min(
        value + rain,
        lastTimeStep * getRate(input.infiltration, cell, input.infiltrationRate)
      );
      rainIn += rain * area[cell];
      infiltrationLoss += infiltration * area[cell];
      return (value + rain - infiltration) * area[cell];
    });
    const requested = new Array<number>(cellCount).fill(0);
    faces.forEach(({before, after}, index) => {
      const discharge = candidate[index];
      const donor = discharge > 0 ? before : after;
      if (discharge !== 0) requested[donor] += lastTimeStep * Math.abs(discharge);
    });
    faceDischarge = faces.map(({before, after}, index) => {
      const discharge = candidate[index];
      if (discharge === 0) return 0;
      const donor = discharge > 0 ? before : after;
      return discharge * Math.min(1, water[donor] / requested[donor]);
    });
    faces.forEach(({before, after}, index) => {
      const transported = faceDischarge[index] * lastTimeStep;
      if (before >= 0) water[before] -= transported;
      if (after >= 0) water[after] += transported;
      if (before < 0 || after < 0) outflow += Math.abs(transported);
    });
    depth.forEach((value, cell) => {
      depth[cell] = validity[cell] ? Math.max(0, water[cell] / area[cell]) : 0;
      maximumDepth[cell] = validity[cell] ? Math.max(maximumDepth[cell], value, depth[cell]) : 0;
    });
    simulatedTime += lastTimeStep;
    iterationCount++;
  }
  const velocityComponents = elevation.map(() => [0, 0]);
  faces.forEach(({before, after, width: faceWidth, axis}, index) => {
    if (faceWidth === 0) return;
    const halfFluxPerWidth = faceDischarge[index] / (2 * faceWidth);
    if (before >= 0) velocityComponents[before][axis] += halfFluxPerWidth;
    if (after >= 0) velocityComponents[after][axis] += halfFluxPerWidth;
  });
  const stored = volume();
  return {
    depth,
    maximumDepth,
    faceDischarge,
    validity,
    velocityMagnitude: depth.map((value, cell) =>
      validity[cell] && value > Math.max(dryDepth, 0)
        ? Math.hypot(...velocityComponents[cell]) / value
        : 0
    ),
    iterationCount,
    cflExceeded,
    complete: cflExceeded ? 0 : 1,
    simulatedTime,
    lastTimeStep,
    massBalance: {
      initialStorage: firstVolume,
      rainIn,
      infiltrationLoss,
      outflow,
      stored,
      residual: stored - firstVolume - rainIn + infiltrationLoss + outflow
    }
  };
}

function getRate(values: readonly number[] | undefined, cell: number, fallback: number): number {
  const value = values?.[cell] ?? fallback;
  return Number.isFinite(value) && value >= 0 ? value : fallback;
}

/** Ritter's dry-bed depth profile for the full frictionless one-dimensional shallow-water system. */
export function getRitterDepth(
  distanceFromDam: number,
  seconds: number,
  reservoirDepth: number
): number {
  const waveSpeed = Math.sqrt(GRAVITY * reservoirDepth);
  const similarityCoordinate = distanceFromDam / seconds;
  if (similarityCoordinate <= -waveSpeed) return reservoirDepth;
  if (similarityCoordinate >= 2 * waveSpeed) return 0;
  return (2 * waveSpeed - similarityCoordinate) ** 2 / (9 * GRAVITY);
}
