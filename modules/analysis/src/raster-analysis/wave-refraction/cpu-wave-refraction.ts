// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateCapacity, validateViewLength} from '@luma-contributors/analysis/analysis-core';
import {
  GPU_WAVE_REFRACTION_MAXIMUM_RAYS_PER_CELL,
  GPU_WAVE_REFRACTION_MAXIMUM_STEPS
} from './gpu-wave-refraction';
import {
  getWaveBoundaryCellIndices,
  WAVE_BOUNDARY_MINIMUM_INWARD_COSINE,
  type CPUWaveRefractionBoundary
} from './wave-refraction-boundary';
import {
  getDeepWaterWaveGroupSpeed,
  getDeepWaterWavePhaseSpeed,
  getWaveGroupSpeedRatio,
  getWaveNumber,
  WAVE_GRAVITY
} from './wave-dispersion';
import {
  getWaveRefractionRaysPerBin,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  WAVE_REFRACTION_BIN_STRIDE,
  WAVE_REFRACTION_ENERGY_LIMIT_ROUNDOFF,
  WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY,
  validateWaveRefractionGridDimensions,
  WAVE_REFRACTION_ID,
  WAVE_REFRACTION_PERIOD_BIN_STRIDE,
  WAVE_REFRACTION_SLOTS,
  getGPUWaveRefractionParameterValues,
  type GPUWaveRefractionSettings
} from './wave-refraction-parameters';
import {getSpectralRayEntry} from './wave-refraction-entry';
import {getFootprintDryFraction} from './wave-refraction-step';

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
  /** Optional varying boundary in the order given by `getWaveBoundaryCellIndices`. */
  boundary?: CPUWaveRefractionBoundary;
  /** Rays per cell across the front or along each boundary edge. Defaults to 2. */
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
  /** Energy-weighted mean travel vectors in grid axes, two values per cell. */
  direction: Float32Array;
  rayDensity: Float32Array;
  boundaryShare: Float32Array;
  arrivalTime: Float32Array;
  validity: Uint32Array;
  /** One when any ray used its whole step capacity. */
  iterationLimitReached: number;
  /** One if an energy deposit was clipped. Present with multiple periods or a varying boundary. */
  overflow?: number;
};

/**
 * CPU reference for `GPUWaveRefraction`: the same ray equations, launch rule, bilinear deposit and
 * publication, taking the same settings.
 *
 * What differs from the GPU contributor: rays are integrated and deposits summed in float64
 * rather than float32 with fixed-point sums, and speeds and their gradients
 * are sampled from float64 values. Results agree to the float32 integration error, not bit for
 * bit. Depths are rounded to float32 before the wet test, as on the GPU, and an elevation outside
 * `(-1e30, 1e30)` is no data on both.
 */
export function computeWaveRefractionOnCPU(input: CPUWaveRefractionInput): CPUWaveRefractionResult {
  const {grid, elevation, elevationValidity, boundary} = input;
  const {width, height} = grid;
  const cellCount = width * height;
  if (elevation.length !== cellCount) {
    throw new Error('wave-refraction elevation must contain one value per cell');
  }
  if (elevationValidity && elevationValidity.length !== cellCount) {
    throw new Error('wave-refraction elevationValidity must contain one value per cell');
  }
  const directionBinCount = input.settings.directionBinCount ?? 1;
  const periodBinCount = input.settings.periodBinCount ?? 1;
  const depositsEnergy = periodBinCount > 1 || Boolean(boundary);
  const tracesSpectralFront = depositsEnergy && !boundary;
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
  const boundaryIndices = boundary ? getWaveBoundaryCellIndices(grid) : undefined;
  if (boundary && boundaryIndices) {
    validateViewLength(
      WAVE_REFRACTION_ID,
      'boundary.energyRatio',
      boundary.energyRatio,
      boundaryIndices.length
    );
    validateViewLength(
      WAVE_REFRACTION_ID,
      'boundary.directionFromDegrees',
      boundary.directionFromDegrees,
      boundaryIndices.length
    );
  }
  if (depositsEnergy) {
    validateWaveRefractionGridDimensions(WAVE_REFRACTION_ID, grid);
    validateCapacity(
      WAVE_REFRACTION_ID,
      'raysPerCell',
      raysPerCell,
      1,
      GPU_WAVE_REFRACTION_MAXIMUM_RAYS_PER_CELL
    );
    validateCapacity(
      WAVE_REFRACTION_ID,
      'maximumSteps',
      maximumSteps,
      1,
      GPU_WAVE_REFRACTION_MAXIMUM_STEPS
    );
  }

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
  }
  const gradientColumns = new Float64Array(cellCount);
  const gradientRows = new Float64Array(cellCount);

  const prepareMedium = (frequency: number) => {
    const deepLimit = (20 * WAVE_GRAVITY) / (frequency * frequency);
    for (let cell = 0; cell < cellCount; cell++) {
      const boundedDepth = Math.max(depths[cell], minimumDepth);
      if (depositsEnergy && boundedDepth >= deepLimit) {
        phaseSpeeds[cell] = getDeepWaterWavePhaseSpeed(frequency);
        groupSpeeds[cell] = getDeepWaterWaveGroupSpeed(frequency);
      } else {
        const waveNumber = getWaveNumber(frequency, boundedDepth);
        phaseSpeeds[cell] = frequency / waveNumber;
        groupSpeeds[cell] = phaseSpeeds[cell] * getWaveGroupSpeedRatio(waveNumber, boundedDepth);
      }
    }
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
  };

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
  let overflow = 0;

  const spacing = 1 / raysPerCell;
  const raysPerBin = getWaveRefractionRaysPerBin(width, height, raysPerCell, Boolean(boundary));
  const path = input.onRay ? new Float32Array((maximumSteps + 1) * 2) : undefined;

  const tracePeriod = (frequency: number, periodWeight: number, tracksPeriod: boolean) => {
    prepareMedium(frequency);
    const deepGroupSpeed = getDeepWaterWaveGroupSpeed(frequency);
    const deepPhaseSpeed = getDeepWaterWavePhaseSpeed(frequency);

    for (let bin = 0; bin < directionBinCount; bin++) {
      const slot = WAVE_REFRACTION_SLOTS.bins + WAVE_REFRACTION_BIN_STRIDE * bin;
      const launchColumn = parameters[slot];
      const launchRow = parameters[slot + 1];
      const binWeight = parameters[slot + 2] * periodWeight;
      if (!(binWeight > 0)) continue;
      const tracksArrival = tracksPeriod && bin === arrivalBin;
      const offset = parameters[WAVE_REFRACTION_SLOTS.directionOffsets + bin];
      const acrossColumn = -launchRow;
      const acrossRow = launchColumn;
      const minimumAcross = Math.min(0, width * acrossColumn) + Math.min(0, height * acrossRow);
      const maximumAcross = Math.max(0, width * acrossColumn) + Math.max(0, height * acrossRow);
      const minimumAlong = Math.min(0, width * launchColumn) + Math.min(0, height * launchRow);

      for (let ray = 0; ray < raysPerBin; ray++) {
        let column: number;
        let row: number;
        let directionColumn = launchColumn;
        let directionRow = launchRow;
        let enter = 0;
        let projectedSpacing = spacing;
        let boundaryEnergy = 1;
        let boundaryCell: number | undefined;
        if (boundary && boundaryIndices) {
          const edgeCell = Math.floor(ray / raysPerCell);
          const along = ((ray % raysPerCell) + 0.5) * spacing;
          const edge = getBoundaryEdgePosition(edgeCell, along, width, height);
          boundaryCell = boundaryIndices[edge.slot];
          boundaryEnergy = boundary.energyRatio[edge.slot];
          const bearing = boundary.directionFromDegrees[edge.slot];
          if (!(boundaryEnergy > 0 && Number.isFinite(boundaryEnergy) && Number.isFinite(bearing)))
            continue;
          const fromBearing = ((bearing % 360) * Math.PI) / 180 + offset;
          directionColumn = -Math.sin(fromBearing);
          directionRow = -Math.cos(fromBearing) * parameters[WAVE_REFRACTION_SLOTS.rowNorthSign];
          const inwardCosine = directionColumn * edge.normalColumn + directionRow * edge.normalRow;
          if (inwardCosine <= WAVE_BOUNDARY_MINIMUM_INWARD_COSINE) continue;
          projectedSpacing = inwardCosine / raysPerCell;
          column = edge.column + edge.normalColumn * Math.max(1e-3, edge.column * 2 ** -23);
          row = edge.row + edge.normalRow * Math.max(1e-3, edge.row * 2 ** -23);
        } else {
          const acrossOffset = minimumAcross + (ray + 0.5) * spacing;
          if (acrossOffset >= maximumAcross) break;
          const originColumn = acrossOffset * acrossColumn;
          const originRow = acrossOffset * acrossRow;
          if (depositsEnergy) {
            const entry = getSpectralRayEntry(
              originColumn,
              originRow,
              launchColumn,
              launchRow,
              width,
              height
            );
            if (!entry) continue;
            ({column, row, enter} = entry);
            if (!(sample(depths, column, row) > minimumDepth)) continue;
            boundaryCell =
              Math.min(Math.floor(row), height - 1) * width +
              Math.min(Math.floor(column), width - 1);
            const inset = Math.min(0.001, 0.5 * entry.chord);
            const insetColumn = column + inset * launchColumn;
            const insetRow = row + inset * launchRow;
            // Keep the usual subcell start where it is resolved in float32. Trace grazing
            // rays from the face so an unresolved normal coordinate cannot move the start
            // along it. The CPU keeps the displacement in its wider position arithmetic.
            if (
              Math.fround(insetColumn) > 0 &&
              Math.fround(insetColumn) < width &&
              Math.fround(insetRow) > 0 &&
              Math.fround(insetRow) < height &&
              sample(depths, insetColumn, insetRow) > minimumDepth
            ) {
              // Depth is linear along the outside half-cell except at a tangential centre line.
              const crossing = Math.min(
                getCentreLineCrossing(column, insetColumn),
                getCentreLineCrossing(row, insetRow)
              );
              if (
                crossing >= 1 ||
                sample(
                  depths,
                  column + crossing * (insetColumn - column),
                  row + crossing * (insetRow - row)
                ) > minimumDepth
              ) {
                column = insetColumn;
                row = insetRow;
              }
            }
          } else {
            enter = -1e30;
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

            column = originColumn + (enter + 1e-3) * launchColumn;
            row = originRow + (enter + 1e-3) * launchRow;
          }
        }
        if (!tracesSpectralFront && (column <= 0 || row <= 0 || column >= width || row >= height))
          continue;
        if (!tracesSpectralFront && !(sample(depths, column, row) > minimumDepth)) continue;
        const rayDensity = binWeight * projectedSpacing * stepSize;
        const launchGroupSpeed = sample(groupSpeeds, column, row);
        const rayFlux = depositsEnergy
          ? 0
          : ((rayDensity * launchGroupSpeed) / deepGroupSpeed) * boundaryEnergy;
        // The boundary cell the ray enters through decides whether it counts as shallow.
        const launchCell =
          boundaryCell ??
          Math.min(Math.floor(row), height - 1) * width + Math.min(Math.floor(column), width - 1);
        const isBoundaryShallow = depths[launchCell] < deepWaterDepth;
        let travelTime = boundary ? 0 : ((enter - minimumAlong) * cellSize) / deepPhaseSpeed;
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

          // Cut the step at the grid edge or the first depth-threshold crossing.
          const deltaColumn = nextColumn - column;
          const deltaRow = nextRow - row;
          let inside = 1;
          if (nextColumn <= 0 && (!tracesSpectralFront || deltaColumn < 0))
            inside = Math.min(inside, column / -deltaColumn);
          if (nextColumn >= width && (!tracesSpectralFront || deltaColumn > 0))
            inside = Math.min(inside, (width - column) / deltaColumn);
          if (nextRow <= 0 && (!tracesSpectralFront || deltaRow < 0))
            inside = Math.min(inside, row / -deltaRow);
          if (nextRow >= height && (!tracesSpectralFront || deltaRow > 0))
            inside = Math.min(inside, (height - row) / deltaRow);
          inside = Math.min(Math.max(inside, 0), 1);
          const crossingColumn = getCentreLineCrossing(column, nextColumn);
          const crossingRow = getCentreLineCrossing(row, nextRow);
          const nearer = Math.min(crossingColumn, crossingRow);
          const farther = Math.max(crossingColumn, crossingRow);
          const isDryAt = (share: number) =>
            !(sample(depths, column + share * deltaColumn, row + share * deltaRow) > minimumDepth);
          let travelled = 1;
          let goesOn = false;
          if (depositsEnergy) {
            const shiftedColumn = column - 0.5;
            const shiftedRow = row - 0.5;
            const anchorColumn = Math.floor(shiftedColumn);
            const anchorRow = Math.floor(shiftedRow);
            let start = 0;
            travelled = inside;
            goesOn = inside === 1;
            for (const end of [Math.min(nearer, inside), Math.min(farther, inside), inside]) {
              if (!(end > start)) continue;
              const middle = 0.5 * (start + end);
              const baseColumn = Math.min(
                width - 2,
                Math.max(
                  0,
                  anchorColumn + Math.floor(shiftedColumn - anchorColumn + middle * deltaColumn)
                )
              );
              const baseRow = Math.min(
                height - 2,
                Math.max(0, anchorRow + Math.floor(shiftedRow - anchorRow + middle * deltaRow))
              );
              const localColumn = shiftedColumn - baseColumn;
              const localRow = shiftedRow - baseRow;
              const cell = baseRow * width + baseColumn;
              const dry = getFootprintDryFraction(
                [depths[cell], depths[cell + 1], depths[cell + width], depths[cell + width + 1]],
                Math.min(1, Math.max(0, localColumn + start * deltaColumn)),
                Math.min(1, Math.max(0, localRow + start * deltaRow)),
                Math.min(1, Math.max(0, localColumn + end * deltaColumn)),
                Math.min(1, Math.max(0, localRow + end * deltaRow)),
                minimumDepth
              );
              if (dry <= 1) {
                travelled = start + (end - start) * dry;
                goesOn = false;
                break;
              }
              start = end;
            }
          } else if (nearer < inside && isDryAt(nearer)) travelled = nearer;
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
            const weightedDensity = rayDensity * travelled * weight;
            let deposit = stepFlux * weight;
            if (depositsEnergy) {
              const ratio = boundaryEnergy * (launchGroupSpeed / groupSpeeds[cell]);
              if (
                weightedDensity > 0 &&
                ratio >
                  WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY *
                    (1 + WAVE_REFRACTION_ENERGY_LIMIT_ROUNDOFF)
              )
                overflow = 1;
              deposit =
                weightedDensity * Math.min(ratio, WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY);
            }
            flux[cell] += deposit;
            momentColumns[cell] += deposit * middleColumn;
            momentRows[cell] += deposit * middleRow;
            density[cell] += weightedDensity;
            if (isBoundaryShallow) boundaryFlux[cell] += deposit;
            if (tracksArrival && weight > 0.2) {
              const along =
                (cornerColumn + 0.5 - depositColumn) * middleColumn +
                (cornerRow + 0.5 - depositRow) * middleRow;
              arrivals[cell] = Math.min(
                arrivals[cell],
                Math.max(depositTime + along * slowness, 0)
              );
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
  };

  if (periodBinCount === 1) {
    tracePeriod(angularFrequency, 1, true);
  } else {
    for (let periodBin = 0; periodBin < periodBinCount; periodBin++) {
      const slot = WAVE_REFRACTION_SLOTS.periodBins + WAVE_REFRACTION_PERIOD_BIN_STRIDE * periodBin;
      tracePeriod(
        parameters[slot],
        parameters[slot + 1],
        periodBin === parameters[WAVE_REFRACTION_SLOTS.arrivalPeriodBin]
      );
    }
  }

  const result: CPUWaveRefractionResult = {
    energyRatio: new Float32Array(cellCount),
    direction: new Float32Array(cellCount * 2),
    rayDensity: new Float32Array(cellCount),
    boundaryShare: new Float32Array(cellCount),
    arrivalTime: new Float32Array(cellCount).fill(Number.NaN),
    validity: new Uint32Array(cellCount),
    iterationLimitReached,
    ...(depositsEnergy ? {overflow} : {})
  };
  const deepGroupSpeed = getDeepWaterWaveGroupSpeed(angularFrequency);
  for (let cell = 0; cell < cellCount; cell++) {
    if (!(depths[cell] > minimumDepth)) continue;
    result.validity[cell] = 1;
    result.energyRatio[cell] = depositsEnergy
      ? flux[cell]
      : (flux[cell] * deepGroupSpeed) / groupSpeeds[cell];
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

// Enumerates the four sides in perimeter order, including each corner on both adjoining sides.
function getBoundaryEdgePosition(edgeCell: number, along: number, width: number, height: number) {
  if (edgeCell < width) {
    return {slot: edgeCell, column: edgeCell + along, row: 0, normalColumn: 0, normalRow: 1};
  }
  edgeCell -= width;
  if (edgeCell < height) {
    return {
      slot: width - 1 + edgeCell,
      column: width,
      row: edgeCell + along,
      normalColumn: -1,
      normalRow: 0
    };
  }
  edgeCell -= height;
  if (edgeCell < width) {
    return {
      slot: width + height - 2 + edgeCell,
      column: width - edgeCell - along,
      row: height,
      normalColumn: 0,
      normalRow: -1
    };
  }
  edgeCell -= width;
  return {
    slot: (2 * width + height - 3 + edgeCell) % (2 * (width + height) - 4),
    column: 0,
    row: height - edgeCell - along,
    normalColumn: 1,
    normalRow: 0
  };
}
