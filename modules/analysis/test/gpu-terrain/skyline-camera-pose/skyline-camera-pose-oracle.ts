// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  getGPUSkylineCameraPoseParameterValues,
  type GPUSkylineCameraPoseGrid,
  type SkylineCameraPose,
  type SkylineCameraPosePolishInput
} from '../../../src/gpu-terrain/skyline-camera-pose/index';

import {SKYLINE_PARAMETER_SLOTS} from '../../../src/gpu-terrain/skyline-camera-pose/skyline-camera-pose-parameters';

type Vector = readonly [number, number, number];
const RADIANS = Math.PI / 180;
const dot = (left: Vector, right: Vector) =>
  left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
const wrap = (value: number, period: number) => ((value % period) + period) % period;

function cameraBasis(pose: SkylineCameraPose, width: number) {
  const yaw = wrap(pose.yaw, 360) * RADIANS;
  const pitch = pose.pitch * RADIANS;
  const roll = pose.roll * RADIANS;
  const north: Vector = [Math.sin(yaw), Math.cos(yaw), 0];
  const right: Vector = [north[1], -north[0], 0];
  const down: Vector = [north[0] * Math.sin(pitch), north[1] * Math.sin(pitch), -Math.cos(pitch)];
  const forward: Vector = [north[0] * Math.cos(pitch), north[1] * Math.cos(pitch), Math.sin(pitch)];
  const x = right.map((value, index) => value * Math.cos(roll) + down[index] * Math.sin(roll)) as [
    number,
    number,
    number
  ];
  const y = down.map((value, index) => value * Math.cos(roll) - right[index] * Math.sin(roll)) as [
    number,
    number,
    number
  ];
  const focal = width / 2 / Math.tan((pose.horizontalFieldOfView * RADIANS) / 2);
  return {x, y, forward, focal};
}

/** Rigi's circular horizon lookup in degrees, with a cropped-window no-data rule. */
function horizonAt(horizon: Float32Array, azimuth: number, azimuthCount: number, first: number) {
  const position = wrap(azimuth - (first * 360) / azimuthCount, 360) / (360 / azimuthCount);
  let lowerIndex = Math.floor(position);
  let fraction = position - lowerIndex;
  let lower = horizon[lowerIndex];
  let upper = horizon[(lowerIndex + 1) % azimuthCount];
  if (fraction === 0 && Math.abs(lower) < 90 && !(Math.abs(upper) < 90)) {
    upper = lower;
    lowerIndex = wrap(lowerIndex - 1, azimuthCount);
    lower = horizon[lowerIndex];
    fraction = 1;
  }
  if (!(Math.abs(lower) < 90 && Math.abs(upper) < 90)) return undefined;
  return {
    elevation: lower * (1 - fraction) + upper * fraction,
    slope: ((upper - lower) * azimuthCount) / 360,
    fraction
  };
}

/** Port of Rigi's forward projection and topmost profile crossing at each column center. */
export function renderSkylineRows(
  pose: SkylineCameraPose,
  width: number,
  height: number,
  horizon: Float32Array,
  azimuthCount = horizon.length,
  firstAzimuthIndex = 0
): Float32Array {
  const basis = cameraBasis(pose, width);
  const rows = new Float32Array(width).fill(NaN);
  let previous: [number, number] | null = null;
  // Oversample the piecewise-linear angular profile before rasterizing projected line segments.
  const subdivisions = 8;
  const intervals = horizon.length === azimuthCount ? azimuthCount : horizon.length - 1;
  for (let index = 0; index <= intervals * subdivisions; index++) {
    const position = index / subdivisions;
    const lower = Math.floor(position);
    const fraction = position - lower;
    const azimuth = ((firstAzimuthIndex + position) * 360) / azimuthCount;
    const first = horizon[lower % azimuthCount];
    const next = horizon[(lower + 1) % azimuthCount];
    const angle = fraction === 0 ? first : first * (1 - fraction) + next * fraction;
    const elevation =
      Math.abs(first) < 90 && (fraction === 0 || Math.abs(next) < 90) ? angle * RADIANS : NaN;
    const direction: Vector = [
      Math.sin(azimuth * RADIANS) * Math.cos(elevation),
      Math.cos(azimuth * RADIANS) * Math.cos(elevation),
      Math.sin(elevation)
    ];
    const depth = dot(direction, basis.forward);
    if (!(depth > 1e-6)) {
      previous = null;
      continue;
    }
    const x = width / 2 + (basis.focal * dot(direction, basis.x)) / depth;
    const y = height / 2 + (basis.focal * dot(direction, basis.y)) / depth;
    if (previous) {
      const [firstX, firstY] = previous;
      const first = Math.max(0, Math.ceil(Math.min(x, firstX) - 0.5));
      const last = Math.min(width - 1, Math.floor(Math.max(x, firstX) - 0.5));
      for (let column = first; column <= last; column++) {
        const fraction = x === firstX ? 0 : (column + 0.5 - firstX) / (x - firstX);
        const row = firstY + fraction * (y - firstY);
        if (!(rows[column] <= row)) rows[column] = row;
      }
    }
    previous = [x, y];
  }
  return rows;
}

type GridInput = Omit<SkylineCameraPosePolishInput, 'yawCosts' | 'yawBestIds' | 'candidates'>;

/** Scalar float64 port of the Rigi coarse truncated loss using its exact camera rays.
 * The ENU basis and serial averaging are independent of the GPU implementation. */
export function scoreSkylineGridOnCPU(input: GridInput, maximumCandidates: number) {
  const {grid, parameters, skylineRows, horizonAngles, azimuthCount} = input;
  const firstAzimuthIndex = parameters[SKYLINE_PARAMETER_SLOTS.firstAzimuthIndex];
  const [
    yawStart,
    yawStep,
    pitchStart,
    pitchStep,
    rollStart,
    rollStep,
    fieldOfViewStart,
    fieldOfViewStep,
    height,
    truncation,
    overlap
  ] = parameters;
  const width = skylineRows.length;
  const costs: number[] = [];
  const yawCosts = new Float32Array(grid.yawCount).fill(NaN);
  const yawBestIds = new Uint32Array(grid.yawCount).fill(0xffffffff);
  for (let fieldOfView = 0; fieldOfView < grid.fieldOfViewCount; fieldOfView++) {
    for (let roll = 0; roll < grid.rollCount; roll++) {
      for (let pitch = 0; pitch < grid.pitchCount; pitch++) {
        for (let yaw = 0; yaw < grid.yawCount; yaw++) {
          const pose = {
            yaw: yawStart + Math.fround(yaw * yawStep),
            pitch: Math.fround(pitchStart + Math.fround(pitch * pitchStep)),
            roll: Math.fround(rollStart + Math.fround(roll * rollStep)),
            horizontalFieldOfView: Math.fround(
              fieldOfViewStart + Math.fround(fieldOfView * fieldOfViewStep)
            )
          };
          const basis = cameraBasis(pose, width);
          let projectedRows: Float32Array | undefined;
          let observed = 0;
          let matched = 0;
          let total = 0;
          for (const [column, row] of skylineRows.entries()) {
            if (!(row >= 0 && row < height)) continue;
            observed++;
            const rayAt = (ordinate: number) =>
              basis.forward.map(
                (value, axis) =>
                  basis.focal * value +
                  (column + 0.5 - width / 2) * basis.x[axis] +
                  (ordinate - height / 2) * basis.y[axis]
              );
            const angles = (ray: number[]) => ({
              azimuth: Math.atan2(ray[0], ray[1]) / RADIANS,
              elevation: Math.atan2(ray[2], Math.hypot(ray[0], ray[1])) / RADIANS
            });
            const ray = rayAt(row);
            const {azimuth, elevation} = angles(ray);
            const terrain =
              Math.hypot(ray[0], ray[1]) <= basis.focal * 1e-6
                ? undefined
                : horizonAt(horizonAngles, azimuth, azimuthCount, firstAzimuthIndex);
            if (!terrain) {
              total += truncation;
              continue;
            }
            // Independent finite difference of the Rigi ENU ray with respect to the image row.
            // Apply the currently selected horizon segment’s slope even at a bin boundary.
            const differenceStep = 1e-3;
            const above = angles(rayAt(row - differenceStep));
            const below = angles(rayAt(row + differenceStep));
            const azimuthDifference = wrap(below.azimuth - above.azimuth + 180, 360) - 180;
            const sensitivity =
              (below.elevation - above.elevation - terrain.slope * azimuthDifference) /
              (2 * differenceStep);
            if (sensitivity * RADIANS * basis.focal >= -1e-6) {
              total += truncation;
              continue;
            }
            matched++;
            const linearResidual = (terrain.elevation - elevation) / sensitivity;
            const predicted = angles(rayAt(row + linearResidual));
            const binDisplacement =
              ((wrap(predicted.azimuth - azimuth + 180, 360) - 180) * azimuthCount) / 360;
            const predictedFraction = terrain.fraction + binDisplacement;
            let residual = Math.abs(linearResidual);
            if (predictedFraction < 0 || predictedFraction > 1) {
              projectedRows ??= renderSkylineRows(
                pose,
                width,
                height,
                horizonAngles,
                azimuthCount,
                firstAzimuthIndex
              );
              const projected = projectedRows[column];
              residual = Number.isFinite(projected) ? Math.abs(projected - row) : truncation;
            }
            total += Math.min(truncation, residual);
          }
          const cost =
            matched >= 4 && matched / observed >= overlap ? Math.fround(total / observed) : NaN;
          if (Number.isFinite(cost) && !(yawCosts[yaw] <= cost)) {
            yawCosts[yaw] = cost;
            yawBestIds[yaw] = costs.length;
          }
          costs.push(cost);
        }
      }
    }
  }
  const ids = costs
    .map((cost, index) => ({cost: Math.fround(cost), index}))
    .filter(({cost}) => Number.isFinite(cost))
    .sort((left, right) => left.cost - right.cost || left.index - right.index)
    .slice(0, maximumCandidates)
    .map(({index}) => index);
  return {scores: Float32Array.from(costs), yawCosts, yawBestIds, ids: Uint32Array.from(ids)};
}

export function createSkylineFixture() {
  const width = 129;
  const imageHeight = 87;
  const truth = {yaw: 359.4, pitch: 4.7, roll: -2.3, horizontalFieldOfView: 61.5};
  const azimuthCount = 720;
  const horizonAngles = Float32Array.from({length: azimuthCount}, (_, index) => {
    const angle = (index * 2 * Math.PI) / azimuthCount;
    return (
      5 +
      4 * Math.sin(3 * angle + 0.2) +
      2.3 * Math.sin(13 * angle + 1) +
      1.1 * Math.cos(31 * angle - 0.5) +
      0.45 * Math.sin(47 * angle + 0.9)
    );
  });
  const skylineRows = renderSkylineRows(truth, width, imageHeight, horizonAngles);
  for (let column = 0; column < width; column++) {
    skylineRows[column] += 0.11 * Math.sin(column * 2.25) + 0.05 * Math.cos(column * 1.71);
    if (column >= 88 && column < 106) skylineRows[column] -= 18;
  }
  skylineRows[4] = NaN;
  skylineRows[124] = imageHeight;
  const grid: GPUSkylineCameraPoseGrid = {
    yawCount: 27,
    pitchCount: 3,
    rollCount: 3,
    fieldOfViewCount: 3
  };
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    imageHeight,
    yaw: {start: 322.5, step: 3},
    pitch: {start: 2, step: 2.5},
    roll: {start: -5, step: 3},
    horizontalFieldOfView: {start: 54, step: 6},
    truncationPixels: 4,
    minimumOverlap: 0.55
  });
  return {truth, grid, parameters, skylineRows, horizonAngles, azimuthCount};
}

/** A textured skyline facing north, a flat horizon facing south, and a 20-column occluder. */
export function createNarrowFieldOfViewFixture() {
  const width = 200;
  const imageHeight = 100;
  const truth = {yaw: 0, pitch: 0, roll: 0, horizontalFieldOfView: 60};
  const azimuthCount = 720;
  const horizonAngles = Float32Array.from({length: azimuthCount}, (_, index) => {
    const yaw = wrap((index * 360) / azimuthCount + 180, 360) - 180;
    if (Math.abs(yaw) >= 45) return 0;
    return 2 + 0.8 * Math.sin(yaw * RADIANS * 13) + 0.45 * Math.cos(yaw * RADIANS * 23);
  });
  const skylineRows = renderSkylineRows(truth, width, imageHeight, horizonAngles);
  for (let column = 72; column < 92; column++) skylineRows[column] = imageHeight / 2 + 15;
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 1, fieldOfViewCount: 2};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    imageHeight,
    yaw: {start: 0, step: 180},
    pitch: {start: 0, step: 0},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 1, step: 59},
    truncationPixels: 8
  });
  return {truth, grid, parameters, skylineRows, horizonAngles, azimuthCount};
}

export function createRepeatingSkylineFixture(yawDisplacement = 180.8) {
  const width = 121;
  const imageHeight = 95;
  const truth = {yaw: 12, pitch: 2, roll: -1, horizontalFieldOfView: 58};
  const azimuthCount = 720;
  const horizonAngles = Float32Array.from({length: azimuthCount}, (_, index) => {
    const angle = (index * 2 * Math.PI) / azimuthCount;
    return 3 + 2 * Math.sin(8 * angle) + Math.sin(20 * angle + 0.7) + 0.5 * Math.cos(38 * angle);
  });
  const skylineRows = renderSkylineRows(truth, width, imageHeight, horizonAngles);
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    imageHeight,
    yaw: {start: truth.yaw, step: yawDisplacement},
    pitch: {start: truth.pitch, step: 0},
    roll: {start: truth.roll, step: 0},
    horizontalFieldOfView: {start: truth.horizontalFieldOfView, step: 0}
  });
  return {truth, grid, parameters, skylineRows, horizonAngles, azimuthCount};
}

export function createRepeatingSkylineGridFixture() {
  const fixture = createRepeatingSkylineFixture();
  const grid = {...fixture.grid, yawCount: 60, pitchCount: 3};
  const {truth} = fixture;
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    imageHeight: 95,
    yaw: {start: truth.yaw, step: 6.05},
    pitch: {start: truth.pitch, step: 0.01},
    roll: {start: truth.roll, step: 0},
    horizontalFieldOfView: {start: truth.horizontalFieldOfView, step: 0}
  });
  return {...fixture, grid, parameters};
}

export function createNorthSeamFixture(yawStart: number) {
  const width = 200001;
  const center = 100000;
  const skylineRows = new Float32Array(width).fill(NaN);
  skylineRows.fill(12, center, center + 4);
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const azimuthCount = 2 ** 24;
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    yaw: {start: yawStart, step: 180},
    pitch: {start: 0, step: 0},
    roll: {start: 0, step: 0},
    horizontalFieldOfView: {start: 1, step: 0},
    imageHeight: 24,
    truncationPixels: 1_000_000
  });
  const focal = width / (2 * Math.tan(0.5 * RADIANS));
  // All rays are level. At column displacement d, azimuth = atan(d/f), the bin
  // elevation is that azimuth times the bin density, and d(elevation)/d(row) = -1/hypot(f,d).
  const expectedCost =
    [0, 1, 2, 3].reduce(
      (sum, displacement) =>
        sum +
        Math.atan(displacement / focal) *
          (azimuthCount / (2 * Math.PI)) *
          RADIANS *
          Math.hypot(focal, displacement),
      0
    ) / 4;
  return {
    grid,
    parameters,
    skylineRows,
    azimuthCount,
    horizonAngles: Float32Array.of(0, 1),
    expectedCost
  };
}

/** Rolled image; the distant southern skyline has a steep local slope but no nearby crossing. */
export function createSteepSegmentFixture() {
  const width = 200;
  const imageHeight = 200;
  const azimuthCount = 36000;
  const truth = {yaw: 0, pitch: 0, roll: 30, horizontalFieldOfView: 60};
  const horizonAngles = Float32Array.from({length: azimuthCount}, (_, index) =>
    index >= 12000 && index <= 24000 ? 30 + 4 * (index % 2) : 0
  );
  const skylineRows = renderSkylineRows(truth, width, imageHeight, horizonAngles);
  for (let column = 80; column < 120; column++) skylineRows[column] += 12;
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    yaw: {start: 0, step: 180},
    pitch: {start: 0, step: 0},
    roll: {start: 30, step: 0},
    horizontalFieldOfView: {start: 60, step: 0},
    imageHeight,
    minimumOverlap: 0.4
  });
  const wrongRows = renderSkylineRows({...truth, yaw: 180}, width, imageHeight, horizonAngles);
  return {grid, parameters, skylineRows, horizonAngles, azimuthCount, wrongRows, truth};
}

export function createInvertedSkylineFixture() {
  const width = 129;
  const imageHeight = 87;
  const truth = {yaw: 0, pitch: 0, roll: 0, horizontalFieldOfView: 60};
  const azimuthCount = 720;
  const horizonAngles = Float32Array.from({length: azimuthCount}, (_, index) => {
    const angle = (index * 2 * Math.PI) / azimuthCount;
    return 7 * Math.cos(angle) + 2 * Math.cos(13 * angle) + Math.sin(8 * angle);
  });
  const skylineRows = renderSkylineRows(truth, width, imageHeight, horizonAngles);
  const grid = {yawCount: 2, pitchCount: 1, rollCount: 2, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(grid, {
    yaw: {start: 180, step: 180},
    pitch: {start: 0, step: 0},
    roll: {start: -180, step: 180},
    horizontalFieldOfView: {start: 60, step: 0},
    imageHeight
  });
  return {grid, parameters, skylineRows, horizonAngles, azimuthCount};
}

export function createOffAxisSkylineFixture() {
  const width = 200001;
  const imageHeight = 24;
  const azimuthCount = 2 ** 24;
  const focal = width / (2 * Math.tan(Math.PI / 3));
  const skylineRows = new Float32Array(width).fill(NaN);
  const columns = [180001, 180002, 180003, 180004];
  const bins = columns.map(
    column => (Math.atan((column + 0.5 - width * 0.5) / focal) * azimuthCount) / (2 * Math.PI)
  );
  const firstAzimuthIndex = Math.floor(bins[0]);
  const horizonAngles = new Float32Array(Math.floor(bins[3]) - firstAzimuthIndex + 2).fill(NaN);
  for (const [index, bin] of bins.entries()) {
    const lower = Math.floor(bin);
    horizonAngles[lower - firstAzimuthIndex] = lower - bin;
    horizonAngles[lower - firstAzimuthIndex + 1] = lower + 1 - bin;
    skylineRows[columns[index]] = imageHeight * 0.5;
  }
  const grid = {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(
    grid,
    {
      yaw: {start: 0, step: 0},
      pitch: {start: 0, step: 0},
      roll: {start: 0, step: 0},
      horizontalFieldOfView: {start: 120, step: 0},
      imageHeight,
      firstAzimuthIndex,
      minimumOverlap: 1
    },
    azimuthCount
  );
  return {grid, parameters, skylineRows, horizonAngles, azimuthCount, bins};
}

export function createHorizonEndpointFixture(
  firstAzimuthIndex: number,
  minimumOverlap: number,
  firstColumn: number,
  exclusiveEnd: number
) {
  const azimuthCount = 8;
  const grid = {yawCount: 1, pitchCount: 1, rollCount: 1, fieldOfViewCount: 1};
  const parameters = getGPUSkylineCameraPoseParameterValues(
    grid,
    {
      yaw: {start: 0, step: 0},
      pitch: {start: 0, step: 0},
      roll: {start: 0, step: 0},
      horizontalFieldOfView: {start: 60, step: 0},
      imageHeight: 20,
      minimumOverlap,
      firstAzimuthIndex
    },
    azimuthCount
  );
  return {
    grid,
    parameters,
    azimuthCount,
    skylineRows: new Float32Array(9).fill(NaN).fill(10, firstColumn, exclusiveEnd),
    horizonAngles: Float32Array.of(0, 0)
  };
}
