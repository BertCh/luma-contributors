// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import type {GPUTerrainTraversabilityProfile} from '../../../src/gpu-terrain/traversability-cost/index';

export const PLANE_GRID: GPURasterMetadata = {
  width: 5,
  height: 4,
  affine: [8, 12, 0, 6, -16, 0],
  pixelInterpretation: 'area'
};
export const PLANE = Float32Array.from(
  {length: PLANE_GRID.width * PLANE_GRID.height},
  (_, index) => 200 + (index % PLANE_GRID.width) - Math.floor(index / PLANE_GRID.width)
);

export const TOBLER_PROFILE: GPUTerrainTraversabilityProfile = {
  speedKilometresPerHour: 6,
  gradeSensitivity: 3.5,
  preferredGrade: -0.05
};
export const WHEELCHAIR_PROFILE: GPUTerrainTraversabilityProfile = {
  speedKilometresPerHour: 4,
  maximumSlope: 0.0833,
  maximumStepHeight: 0.02
};

type Surface = {
  classes: Uint32Array;
  multipliers: readonly (number | null)[];
  validity?: Uint32Array;
  noDataValue?: number;
};

type ReferenceInputs = {
  grid: GPURasterMetadata;
  elevation: Float32Array | Uint32Array | Int32Array;
  elevationValidity?: Uint32Array;
  elevationNoDataValue?: number;
  elevationScale?: number;
  elevationOffset?: number;
  surface?: Surface;
  profile: GPUTerrainTraversabilityProfile;
  radius?: number;
  cellSizeMode?: GPURasterCellSizeMode;
};

/** Float64 reference using reciprocal speeds and enumerating the unordered window pairs. */
export function computeTraversabilityReference(inputs: ReferenceInputs) {
  const {grid, profile, surface} = inputs;
  const {width, height} = grid;
  const count = width * height;
  const radius = inputs.radius ?? 1;
  const cellSizeMode = inputs.cellSizeMode ?? 'uniform';
  const [columnX, rowX, , columnY, rowY, originY] = grid.affine;
  const centerOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const elevation = Array.from(inputs.elevation, (raw, index) =>
    inputs.elevationValidity?.[index] === 0 || raw === inputs.elevationNoDataValue
      ? NaN
      : raw * (inputs.elevationScale ?? 1) + (inputs.elevationOffset ?? 0)
  );
  const getGroundSize = (rowCoordinate: number) => {
    const rowYCoordinate = originY + rowY * (rowCoordinate + centerOffset);
    const columnSize = Math.hypot(columnX, columnY);
    const rowSize = Math.hypot(rowX, rowY);
    if (cellSizeMode === 'uniform') return [columnSize, rowSize];

    const semiMajor = 6378137;
    const semiMinor = semiMajor * (1 - 1 / 298.257223563);
    const latitude =
      cellSizeMode === 'geographic'
        ? (rowYCoordinate * Math.PI) / 180
        : 2 * Math.atan(Math.exp(rowYCoordinate / semiMajor)) - Math.PI / 2;
    const curvatureRadius = Math.hypot(
      semiMajor * Math.cos(latitude),
      semiMinor * Math.sin(latitude)
    );
    const primeVertical = semiMajor ** 2 / curvatureRadius;
    const meridional = (semiMajor * semiMinor) ** 2 / curvatureRadius ** 3;
    const longitudeRadiansPerUnit = cellSizeMode === 'geographic' ? Math.PI / 180 : 1 / semiMajor;
    const latitudeRadiansPerUnit =
      cellSizeMode === 'geographic' ? Math.PI / 180 : Math.cos(latitude) / semiMajor;
    return [
      columnSize * primeVertical * Math.cos(latitude) * longitudeRadiansPerUnit,
      rowSize * meridional * latitudeRadiansPerUnit
    ];
  };
  const pace = (grade: number) =>
    3.6 /
    (profile.speedKilometresPerHour *
      Math.exp(-(profile.gradeSensitivity ?? 0) * Math.abs(grade - (profile.preferredGrade ?? 0))));
  const heightAt = (column: number, row: number) =>
    row >= 0 && row < height && column >= 0 && column < width
      ? elevation[row * width + column]
      : NaN;
  const derivative = (before: number, center: number, after: number) => {
    const available = [center - before, after - center].filter(Number.isFinite);
    return available.reduce((total, rise) => total + rise, 0) / Math.max(1, available.length);
  };
  const slopeLimit = profile.maximumSlope ?? Infinity;
  const stepLimit = profile.maximumStepHeight ?? Infinity;
  const fitsCost = (cost: number) => Number.isFinite(Math.fround(cost)) && Math.fround(cost) > 0;
  const isotropicCost = new Array<number>(count).fill(NaN);
  const factor = new Array<number>(count).fill(0);
  for (let cell = 0; cell < count; cell++) {
    const center = elevation[cell];
    if (!Number.isFinite(center)) continue;
    const label = surface?.classes[cell];
    const classMultiplier = !surface
      ? 1
      : label === undefined || label === surface.noDataValue || surface.validity?.[cell] === 0
        ? 0
        : (surface.multipliers[label] ?? 0);
    if (!(classMultiplier > 0)) continue;

    const column = cell % width;
    const row = Math.floor(cell / width);
    const columnRise = derivative(heightAt(column - 1, row), center, heightAt(column + 1, row));
    const rowRise = derivative(heightAt(column, row - 1), center, heightAt(column, row + 1));
    const [columnSize, rowSize] = getGroundSize(row);
    const grade = Math.hypot(columnRise / columnSize, rowRise / rowSize);
    if (grade > slopeLimit) continue;

    const window: {columnOffset: number; rowOffset: number; value: number}[] = [];
    for (let sampleRow = -radius; sampleRow <= radius; sampleRow++) {
      for (let sampleColumn = -radius; sampleColumn <= radius; sampleColumn++) {
        const value = heightAt(column + sampleColumn, row + sampleRow);
        if (Number.isFinite(value)) {
          window.push({columnOffset: sampleColumn, rowOffset: sampleRow, value});
        }
      }
    }
    const hasStep = window.some((first, firstIndex) =>
      window
        .slice(firstIndex + 1)
        .some(
          second =>
            Math.abs(first.columnOffset - second.columnOffset) <= 1 &&
            Math.abs(first.rowOffset - second.rowOffset) <= 1 &&
            Math.abs(first.value - second.value) > stepLimit
        )
    );
    if (hasStep) continue;
    const meanSquaredResidual =
      window.reduce(
        (total, {columnOffset, rowOffset, value}) =>
          total + (value - (center + columnRise * columnOffset + rowRise * rowOffset)) ** 2,
        0
      ) / window.length;
    factor[cell] =
      classMultiplier * (1 + (profile.roughnessWeight ?? 0) * Math.sqrt(meanSquaredResidual));
    const cost = (factor[cell] * (pace(grade) + pace(-grade))) / 2;
    if (fitsCost(cost)) isotropicCost[cell] = cost;
  }

  const edgeOffsets = [
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1]
  ];
  const directionalCosts = edgeOffsets.flatMap(([columnStep, rowStep]) =>
    elevation.map((value, cell) => {
      const column = (cell % width) + columnStep;
      const row = Math.floor(cell / width);
      const destinationRow = row + rowStep;
      if (column < 0 || column >= width || destinationRow < 0 || destinationRow >= height) {
        return Infinity;
      }
      const destination = destinationRow * width + column;
      if (factor[cell] === 0 || factor[destination] === 0) return Infinity;
      const [columnSize, rowSize] = getGroundSize(row + rowStep / 2);
      const distance = Math.hypot(columnStep * columnSize, rowStep * rowSize);
      const rise = elevation[destination] - value;
      const grade = rise / distance;
      if (Math.abs(grade) > slopeLimit || Math.abs(rise) > stepLimit) return Infinity;
      const cost = (distance * pace(grade) * (factor[cell] + factor[destination])) / 2;
      return fitsCost(cost) ? cost : Infinity;
    })
  );
  return {
    isotropicCost,
    directionalCosts,
    validity: isotropicCost.map(value => Number(Number.isFinite(value))),
    impassableMask: factor.map(value => Number(value === 0))
  };
}

export const STEP_GRID: GPURasterMetadata = {
  width: 5,
  height: 3,
  affine: [2, 0, 0, 0, -2, 0],
  pixelInterpretation: 'area'
};
export const STEP = Float32Array.from({length: STEP_GRID.width * STEP_GRID.height}, (_, index) =>
  index % STEP_GRID.width < 2 ? 0 : 0.125
);
