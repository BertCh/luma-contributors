// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFixedPointMagnitudeUnitExponent} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_DEFAULT_SUPPORT_SIGMA} from '../operations/splat-limits';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from '../operations/splat-voxel-grid';

export const SPLAT_MEASUREMENT_ID = 'gpu-splat-measurement';
export const SPLAT_MEASUREMENT_OPERATION = 'GPUSplatMeasurement';
export const MEASUREMENT_INVALID_WORD = 0;
export const MEASUREMENT_UNRESOLVED_WORD = 2;

/** Origin xyz, cell size, support sigma and density isovalue. */
export const GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH = 6;
/** Bounds voxelization scratch and the number of independent field queries. */
export const SPLAT_MEASUREMENT_MAXIMUM_CELLS = 262144;
/** Bounds one packed geometry request and the per-row diagnostics. */
export const SPLAT_MEASUREMENT_MAXIMUM_QUERIES = 262144;
/** Bounds mesh storage and the BVH depth. */
export const SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES = 65536;
/** The full node count of the largest complete binary tree. */
export const SPLAT_MEASUREMENT_MAXIMUM_VISITED_NODES = 2 * SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES - 1;
export const SPLAT_MEASUREMENT_DEFAULT_VISITED_NODES = 2048;
/** Local-coordinate envelope, leaving float32 headroom for dot and cross products. */
export const SPLAT_MEASUREMENT_COORDINATE_LIMIT = 2 ** 20;
/** Leaves headroom for the squared length of subdivided edges in scene units. */
export const SPLAT_MEASUREMENT_MINIMUM_CELL_SIZE = 2 ** -24;
// Adjacent voxel centres must be at least two relative float32 ULPs apart.
const MINIMUM_RELATIVE_CELL_SIZE = 2 ** -22;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** One accumulator unit per possible term leaves half the floor as rounding headroom. */
export function getSplatMeasurementDensityFloor(sceneRows: number): number {
  const maximumTerms = Math.max(1, sceneRows);
  return maximumTerms * 2 ** getFixedPointMagnitudeUnitExponent(1, maximumTerms);
}

/** Per-frame settings for the sampled sum-of-Gaussians surface. */
export type GPUSplatMeasurementSettings = {
  /** Mahalanobis cutoff for density terms. Defaults to 3. */
  supportSigma?: number;
  /** Density level at least the contributor's minimumIsovalue. Defaults to 0.5. */
  isovalue?: number;
};

/**
 * Packs the live affine and density settings with the one-row accumulator floor. Use the
 * contributor's minimumIsovalue for its scene sizes and keep grid dimensions fixed across updates.
 */
export function getGPUSplatMeasurementParameterValues(
  settings: GPUSplatMeasurementSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateSplatMeasurementGrid(SPLAT_MEASUREMENT_ID, grid);
  return packSplatMeasurementParameters(SPLAT_MEASUREMENT_ID, settings, grid);
}

export function validateSplatMeasurementGrid(id: string, grid: GPUSplatVoxelGrid): number {
  const cellCount = validateSplatVoxelGrid(id, grid);
  validateMaximumCount(id, 'grid cell count', cellCount, SPLAT_MEASUREMENT_MAXIMUM_CELLS);
  validateRequirement(
    id,
    grid.dimensions.every(dimension => dimension >= 2),
    'grid.dimensions must have at least 2 samples on each axis'
  );
  return cellCount;
}

export function packSplatMeasurementParameters(
  id: string,
  {supportSigma = GPU_SPLAT_DEFAULT_SUPPORT_SIGMA, isovalue = 0.5}: GPUSplatMeasurementSettings,
  grid: GPUSplatVoxelGrid,
  minimumIsovalue = getSplatMeasurementDensityFloor(1)
): Float32Array {
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize, SPLAT_MEASUREMENT_MINIMUM_CELL_SIZE);
  validateFiniteNumber(id, 'supportSigma', supportSigma, 0);
  const encodedSigma = Math.fround(supportSigma);
  const supportSquared = Math.fround(encodedSigma * encodedSigma);
  validateRequirement(
    id,
    encodedSigma > 0 && supportSquared >= MINIMUM_NORMAL_FLOAT32 && Number.isFinite(supportSquared),
    'supportSigma must be positive with a finite normal float32 square'
  );
  validateFiniteNumber(id, 'isovalue', isovalue, minimumIsovalue);
  const words = new Float32Array([...grid.origin, grid.cellSize, encodedSigma, isovalue]);
  for (const [axis, dimension] of grid.dimensions.entries()) {
    const origin = words[axis];
    const cellSize = words[3];
    const farCorner = Math.fround(origin + Math.fround(dimension * cellSize));
    const magnitude = Math.max(Math.abs(origin), Math.abs(farCorner));
    validateRequirement(
      id,
      magnitude <= SPLAT_MEASUREMENT_COORDINATE_LIMIT &&
        cellSize >= magnitude * MINIMUM_RELATIVE_CELL_SIZE,
      `grid.origin[${axis}] and grid.cellSize must bound grid corners to ±${SPLAT_MEASUREMENT_COORDINATE_LIMIT} and keep cells distinguishable in float32`
    );
  }
  return words;
}

/** Used by both the stage parameter translator and the query kernels. @internal */
export const SPLAT_MEASUREMENT_LOCAL_COORDINATES_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MEASUREMENT_COORDINATE_LIMIT: f32 = ${getWGSLFloatLiteral(SPLAT_MEASUREMENT_COORDINATE_LIMIT)};

fn isMeasurementPosition(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z) &&
    all(abs(value) <= vec3f(MEASUREMENT_COORDINATE_LIMIT));
}
`;

export function getSplatMeasurementParameterWGSL(
  dimensions: GPUSplatVoxelGrid['dimensions'],
  minimumIsovalue: number
) {
  return /* wgsl */ `
${SPLAT_MEASUREMENT_LOCAL_COORDINATES_WGSL}
const MINIMUM_CELL_SIZE: f32 = ${getWGSLFloatLiteral(SPLAT_MEASUREMENT_MINIMUM_CELL_SIZE)};
const MINIMUM_RELATIVE_CELL_SIZE: f32 = ${getWGSLFloatLiteral(MINIMUM_RELATIVE_CELL_SIZE)};
const MINIMUM_NORMAL_FLOAT32: f32 = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};
const MINIMUM_ISOVALUE: f32 = ${getWGSLFloatLiteral(minimumIsovalue)};

fn validMeasurementParameters(origin: vec3f, cellSize: f32, sigma: f32, isovalue: f32) -> bool {
  let farCorner = origin + cellSize * vec3f(${dimensions.map(dimension => `${dimension}.0`).join(', ')});
  let magnitude = max(abs(origin), abs(farCorner));
  let supportSquared = sigma * sigma;
  return isMeasurementPosition(origin) && isMeasurementPosition(farCorner) &&
    isFiniteValue(cellSize) && cellSize >= MINIMUM_CELL_SIZE &&
    all(vec3f(cellSize) >= magnitude * MINIMUM_RELATIVE_CELL_SIZE) &&
    isFiniteValue(supportSquared) && sigma > 0.0 && supportSquared >= MINIMUM_NORMAL_FLOAT32 &&
    isFiniteValue(isovalue) && isovalue >= MINIMUM_ISOVALUE;
}
`;
}
