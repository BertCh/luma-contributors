// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getDeepWaterWaveGroupSpeed,
  getDeepWaterWavePhaseSpeed,
  getWaveGroupSpeedRatio,
  getWaveNumber
} from './wave-dispersion';
import {
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  WAVE_REFRACTION_BIN_STRIDE,
  WAVE_REFRACTION_SLOTS,
  getGPUWaveRefractionParameterValues,
  type GPUWaveRefractionSettings
} from './wave-refraction-parameters';

/** Input of {@link computeWaveRefractionOnCPU}. */
export type CPUWaveRefractionInput = {
  /** The grid `GPUWaveRefraction` would be built with. */
  grid: GPURasterMetadata;
  /** Bed elevation per cell, row-major, positive up. NaN marks no data. */
  elevation: Float32Array;
  /** Optional validity per cell; zero marks no data. */
  elevationValidity?: Uint32Array;
  /** The settings `getGPUWaveRefractionParameterValues` would pack. */
  settings: GPUWaveRefractionSettings;
  /** Rays per cell across the incoming front. Defaults to 2. */
  raysPerCell?: number;
  /** Step capacity of one ray. Defaults to `4 * (width + height)`. */
  maximumSteps?: number;
  /**
   * Called with the path of every `rayStride`-th ray of the arrival bin, as `[column, row]` pairs
   * in cell units, for drawing wave orthogonals.
   */
  onRay?: (path: Float32Array) => void;
  /** Keep one ray in this many for `onRay`. Defaults to 8. */
  rayStride?: number;
};

/** Result of {@link computeWaveRefractionOnCPU}: the outputs of `GPUWaveRefraction`. */
export type CPUWaveRefractionResult = {
  energyRatio: Float32Array;
  /** `[column, row]` unit vectors, two values per cell. */
  direction: Float32Array;
  rayDensity: Float32Array;
  boundaryShare: Float32Array;
  arrivalTime: Float32Array;
  validity: Uint32Array;
  /** One when any ray used its whole step capacity. */
  iterationLimitReached: number;
};

/**
 * CPU reference for `GPUWaveRefraction`: the same ray equations, launch rule, bilinear deposit and
 * publication, taking the same settings.
 *
 * What differs from the GPU contributor: rays are integrated and deposits summed in float64
 * rather than float32 with fixed-point sums of 30 fractional bits, and speeds and their gradients
 * are sampled from float64 values. Results agree to the float32 integration error, not bit for
 * bit. Depths are rounded to float32 before the wet test, as on the GPU, and an elevation outside
 * `(-1e30, 1e30)` is no data on both.
 */
export function computeWaveRefractionOnCPU(input: CPUWaveRefractionInput): CPUWaveRefractionResult {
  const {grid, elevation, elevationValidity} = input;
  const {width, height} = grid;
  const cellCount = width * height;
  if (elevation.length !== cellCount) {
    throw new Error('wave-refraction elevation must contain one value per cell');
  }
  if (elevationValidity && elevationValidity.length !== cellCount) {
    throw new Error('wave-refraction elevationValidity must contain one value per cell');
  }
  const directionBinCount = input.settings.directionBinCount ?? 1;
  // Packing validates the settings and applies the same defaults as the GPU path. The packed
  // float32 values are the ones the kernels read.
  const parameters = getGPUWaveRefractionParameterValues(
    input.settings,
    grid,
    new Float32Array(GPU_WAVE_REFRACTION_PARAMETER_LENGTH)
  );
  const cellSize = parameters[WAVE_REFRACTION_SLOTS.cellSize];
  const angularFrequency = parameters[WAVE_REFRACTION_SLOTS.angularFrequency];
  const waterLevel = parameters[WAVE_REFRACTION_SLOTS.waterLevel];
  const minimumDepth = parameters[WAVE_REFRACTION_SLOTS.minimumDepth];
  const stepSize = parameters[WAVE_REFRACTION_SLOTS.stepSize];
  const deepWaterDepth = parameters[WAVE_REFRACTION_SLOTS.deepWaterDepth];
  const arrivalBin = parameters[WAVE_REFRACTION_SLOTS.arrivalBin];
  const raysPerCell = input.raysPerCell ?? 2;
  const maximumSteps = input.maximumSteps ?? 4 * (width + height);
  const rayStride = input.rayStride ?? 8;

  const depths = new Float64Array(cellCount);
  const phaseSpeeds = new Float64Array(cellCount);
  const groupSpeeds = new Float64Array(cellCount);
  for (let cell = 0; cell < cellCount; cell++) {
    const hasElevation =
      elevation[cell] > -1e30 &&
      elevation[cell] < 1e30 &&
      (!elevationValidity || elevationValidity[cell] !== 0);
    const depth = hasElevation ? Math.fround(waterLevel - elevation[cell]) : -1.0e4;
    depths[cell] = depth;
    const boundedDepth = Math.max(depth, minimumDepth);
    const waveNumber = getWaveNumber(angularFrequency, boundedDepth);
    phaseSpeeds[cell] = angularFrequency / waveNumber;
    groupSpeeds[cell] = phaseSpeeds[cell] * getWaveGroupSpeedRatio(waveNumber, boundedDepth);
  }
  const gradientColumns = new Float64Array(cellCount);
  const gradientRows = new Float64Array(cellCount);
  for (let row = 0; row < height; row++) {
    const north = Math.max(row - 1, 0);
    const south = Math.min(row + 1, height - 1);
    for (let column = 0; column < width; column++) {
      const west = Math.max(column - 1, 0);
      const east = Math.min(column + 1, width - 1);
      const cell = row * width + column;
      gradientColumns[cell] =
        (phaseSpeeds[row * width + east] - phaseSpeeds[row * width + west]) / (east - west);
      gradientRows[cell] =
        (phaseSpeeds[south * width + column] - phaseSpeeds[north * width + column]) /
        (south - north);
    }
  }

  const sample = (field: Float64Array, column: number, row: number): number => {
    const shiftedColumn = Math.min(Math.max(column - 0.5, 0), width - 1);
    const shiftedRow = Math.min(Math.max(row - 0.5, 0), height - 1);
    const baseColumn = Math.min(Math.floor(shiftedColumn), width - 2);
    const baseRow = Math.min(Math.floor(shiftedRow), height - 2);
    const fractionColumn = shiftedColumn - baseColumn;
    const fractionRow = shiftedRow - baseRow;
    const cell = baseRow * width + baseColumn;
    const top = field[cell] + (field[cell + 1] - field[cell]) * fractionColumn;
    const bottom =
      field[cell + width] + (field[cell + width + 1] - field[cell + width]) * fractionColumn;
    return top + (bottom - top) * fractionRow;
  };

  // Where a step crosses a line between cell centres, as a share of the step; 2 when it crosses
  // none.
  const getCentreLineCrossing = (start: number, end: number): number => {
    const from = start - 0.5;
    const to = end - 0.5;
    if (Math.floor(from) === Math.floor(to)) return 2;
    return (Math.max(Math.floor(from), Math.floor(to)) - from) / (to - from);
  };

  const flux = new Float64Array(cellCount);
  const momentColumns = new Float64Array(cellCount);
  const momentRows = new Float64Array(cellCount);
  const density = new Float64Array(cellCount);
  const boundaryFlux = new Float64Array(cellCount);
  const arrivals = new Float64Array(cellCount).fill(Infinity);
  let iterationLimitReached = 0;

  const deepGroupSpeed = getDeepWaterWaveGroupSpeed(angularFrequency);
  const deepPhaseSpeed = getDeepWaterWavePhaseSpeed(angularFrequency);
  const spacing = 1 / raysPerCell;
  const raysPerBin = Math.ceil(Math.hypot(width, height) * raysPerCell);
  const path = input.onRay ? new Float32Array((maximumSteps + 1) * 2) : undefined;

  for (let bin = 0; bin < directionBinCount; bin++) {
    const slot = WAVE_REFRACTION_SLOTS.bins + WAVE_REFRACTION_BIN_STRIDE * bin;
    const launchColumn = parameters[slot];
    const launchRow = parameters[slot + 1];
    const binWeight = parameters[slot + 2];
    if (!(binWeight > 0)) continue;
    const tracksArrival = bin === arrivalBin;
    const acrossColumn = -launchRow;
    const acrossRow = launchColumn;
    const minimumAcross = Math.min(0, width * acrossColumn) + Math.min(0, height * acrossRow);
    const maximumAcross = Math.max(0, width * acrossColumn) + Math.max(0, height * acrossRow);
    const minimumAlong = Math.min(0, width * launchColumn) + Math.min(0, height * launchRow);

    for (let ray = 0; ray < raysPerBin; ray++) {
      const acrossOffset = minimumAcross + (ray + 0.5) * spacing;
      if (acrossOffset >= maximumAcross) break;
      const originColumn = acrossOffset * acrossColumn;
      const originRow = acrossOffset * acrossRow;
      let enter = -1e30;
      let leave = 1e30;
      if (Math.abs(launchColumn) > 1e-6) {
        const first = -originColumn / launchColumn;
        const second = (width - originColumn) / launchColumn;
        enter = Math.max(enter, Math.min(first, second));
        leave = Math.min(leave, Math.max(first, second));
      } else if (originColumn <= 0 || originColumn >= width) {
        continue;
      }
      if (Math.abs(launchRow) > 1e-6) {
        const first = -originRow / launchRow;
        const second = (height - originRow) / launchRow;
        enter = Math.max(enter, Math.min(first, second));
        leave = Math.min(leave, Math.max(first, second));
      } else if (originRow <= 0 || originRow >= height) {
        continue;
      }
      if (!(leave > enter)) continue;

      let column = originColumn + (enter + 1e-3) * launchColumn;
      let row = originRow + (enter + 1e-3) * launchRow;
      let directionColumn = launchColumn;
      let directionRow = launchRow;
      if (column <= 0 || row <= 0 || column >= width || row >= height) continue;
      const launchDepth = sample(depths, column, row);
      if (!(launchDepth > minimumDepth)) continue;
      const rayDensity = binWeight * spacing * stepSize;
      const rayFlux = (rayDensity * sample(groupSpeeds, column, row)) / deepGroupSpeed;
      // The boundary cell the ray enters through decides whether it counts as shallow.
      const launchCell =
        Math.min(Math.floor(row), height - 1) * width + Math.min(Math.floor(column), width - 1);
      const isBoundaryShallow = depths[launchCell] < deepWaterDepth;
      let travelTime = ((enter - minimumAlong) * cellSize) / deepPhaseSpeed;
      const keepsPath = path !== undefined && tracksArrival && ray % rayStride === 0;
      let pathLength = 0;
      if (keepsPath) {
        path[0] = column;
        path[1] = row;
        pathLength = 1;
      }

      let step = 0;
      for (; step < maximumSteps; step++) {
        const startBend =
          (-(
            sample(gradientColumns, column, row) * -directionRow +
            sample(gradientRows, column, row) * directionColumn
          ) /
            sample(phaseSpeeds, column, row)) *
          stepSize;
        let middleColumn = directionColumn + 0.5 * startBend * -directionRow;
        let middleRow = directionRow + 0.5 * startBend * directionColumn;
        const middleLength = Math.hypot(middleColumn, middleRow);
        middleColumn /= middleLength;
        middleRow /= middleLength;
        const sampleColumn = column + 0.5 * stepSize * directionColumn;
        const sampleRow = row + 0.5 * stepSize * directionRow;
        const middlePhaseSpeed = sample(phaseSpeeds, sampleColumn, sampleRow);
        const middleBend =
          (-(
            sample(gradientColumns, sampleColumn, sampleRow) * -middleRow +
            sample(gradientRows, sampleColumn, sampleRow) * middleColumn
          ) /
            middlePhaseSpeed) *
          stepSize;
        let nextDirectionColumn = directionColumn + middleBend * -middleRow;
        let nextDirectionRow = directionRow + middleBend * middleColumn;
        const nextLength = Math.hypot(nextDirectionColumn, nextDirectionRow);
        nextDirectionColumn /= nextLength;
        nextDirectionRow /= nextLength;
        const nextColumn = column + stepSize * middleColumn;
        const nextRow = row + stepSize * middleRow;
        const slowness = cellSize / middlePhaseSpeed;

        // How far the ray gets along this step: up to the grid edge, or up to the first point
        // where the water is too shallow. Interpolated depth is lowest at an end of the step or
        // where the step crosses a line between cell centres, so those points are tested, nearest
        // first.
        const deltaColumn = nextColumn - column;
        const deltaRow = nextRow - row;
        let inside = 1;
        if (nextColumn <= 0) inside = Math.min(inside, column / -deltaColumn);
        if (nextColumn >= width) inside = Math.min(inside, (width - column) / deltaColumn);
        if (nextRow <= 0) inside = Math.min(inside, row / -deltaRow);
        if (nextRow >= height) inside = Math.min(inside, (height - row) / deltaRow);
        inside = Math.min(Math.max(inside, 0), 1);
        const crossingColumn = getCentreLineCrossing(column, nextColumn);
        const crossingRow = getCentreLineCrossing(row, nextRow);
        const nearer = Math.min(crossingColumn, crossingRow);
        const farther = Math.max(crossingColumn, crossingRow);
        const isDryAt = (share: number) =>
          !(sample(depths, column + share * deltaColumn, row + share * deltaRow) > minimumDepth);
        let travelled = 1;
        let goesOn = false;
        if (nearer < inside && isDryAt(nearer)) travelled = nearer;
        else if (farther < inside && isDryAt(farther)) travelled = farther;
        else if (inside < 1) travelled = inside;
        else goesOn = !isDryAt(1);

        const depositColumn = column + 0.5 * travelled * deltaColumn;
        const depositRow = row + 0.5 * travelled * deltaRow;
        const baseColumn = Math.floor(depositColumn - 0.5);
        const baseRow = Math.floor(depositRow - 0.5);
        const fractionColumn = depositColumn - 0.5 - baseColumn;
        const fractionRow = depositRow - 0.5 - baseRow;
        const depositTime = travelTime + 0.5 * travelled * stepSize * slowness;
        const stepFlux = rayFlux * travelled;
        for (let corner = 0; corner < 4; corner++) {
          // A corner outside the grid gives its weight to the nearest cell inside.
          const cornerColumn = Math.min(Math.max(baseColumn + (corner & 1), 0), width - 1);
          const cornerRow = Math.min(Math.max(baseRow + (corner >> 1), 0), height - 1);
          const weight =
            (corner & 1 ? fractionColumn : 1 - fractionColumn) *
            (corner >> 1 ? fractionRow : 1 - fractionRow);
          const cell = cornerRow * width + cornerColumn;
          flux[cell] += stepFlux * weight;
          momentColumns[cell] += stepFlux * weight * middleColumn;
          momentRows[cell] += stepFlux * weight * middleRow;
          density[cell] += rayDensity * travelled * weight;
          if (isBoundaryShallow) boundaryFlux[cell] += stepFlux * weight;
          if (tracksArrival && weight > 0.2) {
            const along =
              (cornerColumn + 0.5 - depositColumn) * middleColumn +
              (cornerRow + 0.5 - depositRow) * middleRow;
            arrivals[cell] = Math.min(arrivals[cell], Math.max(depositTime + along * slowness, 0));
          }
        }

        travelTime += stepSize * slowness;
        column += travelled * deltaColumn;
        row += travelled * deltaRow;
        directionColumn = nextDirectionColumn;
        directionRow = nextDirectionRow;
        if (keepsPath) {
          path[pathLength * 2] = column;
          path[pathLength * 2 + 1] = row;
          pathLength++;
        }
        if (!goesOn) break;
      }
      if (step === maximumSteps) iterationLimitReached = 1;
      if (keepsPath && pathLength > 1) input.onRay?.(path.slice(0, pathLength * 2));
    }
  }

  const result: CPUWaveRefractionResult = {
    energyRatio: new Float32Array(cellCount),
    direction: new Float32Array(cellCount * 2),
    rayDensity: new Float32Array(cellCount),
    boundaryShare: new Float32Array(cellCount),
    arrivalTime: new Float32Array(cellCount).fill(Number.NaN),
    validity: new Uint32Array(cellCount),
    iterationLimitReached
  };
  for (let cell = 0; cell < cellCount; cell++) {
    if (!(depths[cell] > minimumDepth)) continue;
    result.validity[cell] = 1;
    result.energyRatio[cell] = (flux[cell] * deepGroupSpeed) / groupSpeeds[cell];
    if (flux[cell] > 0) {
      result.direction[cell * 2] = momentColumns[cell] / flux[cell];
      result.direction[cell * 2 + 1] = momentRows[cell] / flux[cell];
    }
    result.rayDensity[cell] = density[cell];
    if (flux[cell] > 0) result.boundaryShare[cell] = boundaryFlux[cell] / flux[cell];
    if (Number.isFinite(arrivals[cell])) result.arrivalTime[cell] = arrivals[cell];
  }
  return result;
}
