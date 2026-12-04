// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRasterGrid} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type TerrainExposureRaster = {
  shadowHours: Float32Array;
  insolation: Float32Array;
  skyViewFactor: Float32Array;
  validity: Uint32Array;
};

type TerrainExposurePosition = readonly [east: number, north: number];

/** Split at grid lines and sample each resulting piece at its midpoint, with its exact length. */
export function summarizeTerrainExposureAlongLine(
  grid: GPURasterMetadata,
  start: TerrainExposurePosition,
  end: TerrainExposurePosition,
  raster: TerrainExposureRaster
) {
  const id = 'summarizeTerrainExposureAlongLine';
  const cellCount = validateRasterGrid(id, grid);
  const {width, height, affine} = grid;
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' &&
      affine[1] === 0 &&
      affine[3] === 0 &&
      affine[0] !== 0 &&
      affine[4] !== 0,
    'grid must be an axis-aligned area grid'
  );
  const {shadowHours, insolation, skyViewFactor, validity} = raster;
  for (const [name, column] of Object.entries({shadowHours, insolation, skyViewFactor, validity})) {
    validateCapacity(id, name + '.length', column.length, cellCount, cellCount);
  }
  validateRequirement(
    id,
    [...start, ...end].every(Number.isFinite),
    'line endpoints must be finite'
  );
  const [eastStep, , originEast, , northStep, originNorth] = affine;
  const eastTravel = end[0] - start[0];
  const northTravel = end[1] - start[1];
  const length = Math.hypot(eastTravel, northTravel);
  validateRequirement(id, Number.isFinite(length), 'line length must be finite');
  const breaks = [0, 1];
  // Limit crossing work to grid lines in the segment's envelope, including raster edges.
  if (eastTravel !== 0) {
    const fromColumn = (start[0] - originEast) / eastStep;
    const toColumn = (end[0] - originEast) / eastStep;
    const firstColumn = Math.max(0, Math.ceil(Math.min(fromColumn, toColumn)));
    const lastColumn = Math.min(width, Math.floor(Math.max(fromColumn, toColumn)));
    for (let column = firstColumn; column <= lastColumn; column++) {
      const fraction = (originEast + column * eastStep - start[0]) / eastTravel;
      if (fraction > 0 && fraction < 1) breaks.push(fraction);
    }
  }
  if (northTravel !== 0) {
    const fromRow = (start[1] - originNorth) / northStep;
    const toRow = (end[1] - originNorth) / northStep;
    const firstRow = Math.max(0, Math.ceil(Math.min(fromRow, toRow)));
    const lastRow = Math.min(height, Math.floor(Math.max(fromRow, toRow)));
    for (let row = firstRow; row <= lastRow; row++) {
      const fraction = (originNorth + row * northStep - start[1]) / northTravel;
      if (fraction > 0 && fraction < 1) breaks.push(fraction);
    }
  }
  breaks.sort((first, second) => first - second);
  let validLengthMeters = 0;
  let shadowMeterHours = 0;
  let energyWattHoursPerMeter = 0;
  let skyViewSum = 0;
  for (let index = 1; index < breaks.length; index++) {
    const lower = breaks[index - 1];
    const upper = breaks[index];
    if (upper === lower) continue;
    const midpoint = (lower + upper) / 2;
    const column = Math.floor((start[0] - originEast + eastTravel * midpoint) / eastStep);
    const row = Math.floor((start[1] - originNorth + northTravel * midpoint) / northStep);
    if (column < 0 || column >= width || row < 0 || row >= height) continue;
    const cell = row * width + column;
    if (!raster.validity[cell]) continue;
    const weight = length * (upper - lower);
    validLengthMeters += weight;
    shadowMeterHours += raster.shadowHours[cell] * weight;
    energyWattHoursPerMeter += raster.insolation[cell] * weight;
    skyViewSum += raster.skyViewFactor[cell] * weight;
  }
  return {
    lengthMeters: length,
    validLengthMeters,
    shadowMeterHours,
    energyWattHoursPerMeter,
    shadowHours: shadowMeterHours / validLengthMeters,
    insolation: energyWattHoursPerMeter / validLengthMeters,
    skyViewFactor: skyViewSum / validLengthMeters,
    validity: Number(validLengthMeters > 0)
  };
}
