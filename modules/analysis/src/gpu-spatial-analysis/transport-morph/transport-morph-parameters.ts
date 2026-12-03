// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateRasterGrid,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';

export const TRANSPORT_MORPH_OPERATION = 'GPUTransportMorph';

/** Largest number of point rows per marginal. Bounds quantile scan and sort work. */
export const GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT = 65_536;
/** Largest Cartesian plan, including raster plans. Bounds scratch and four-way raster deposition. */
export const GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT = 1_048_576;
/** Per-entry limit. Even a full plan at this weight has a finite float32 total. */
export const GPU_TRANSPORT_MORPH_MAXIMUM_MASS = 1e12;
/** Position limit leaves headroom for projected interpolation and raster affine arithmetic. */
export const GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE = 1e18;

/** Float32 parameter words for a point morph. */
export const GPU_TRANSPORT_MORPH_PARAMETER_LENGTH = 2;
/** Float32 parameter words for a raster morph. */
export const GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH = 8;

/** Per-frame interpolation and mass-check settings. */
export type GPUTransportMorphSettings = {
  /** Displacement time between zero (source) and one (target), inclusive. */
  time: number;
  /** Absolute tolerance on each L1 marginal error and on raster mass closure. Defaults to 1e-5. */
  massTolerance?: number;
  /** Shared raster grid. Omit for point inputs. Pass the grid used to construct the contributor. */
  grid?: GPURasterMetadata;
};

/** Checks that the grid can be represented by the raster kernels. @internal */
export function validateTransportMorphGrid(id: string, grid: GPURasterMetadata): number {
  const cellCount = validateRasterGrid(id, grid);
  validateRasterGridOrthogonal(id, grid);
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine.map(Math.fround);
  const area = Math.fround(Math.abs(columnX * rowY - rowX * columnY));
  validateRequirement(
    id,
    area >= 1e-30 && Number.isFinite(area),
    'grid.affine must encode finite cell area of at least 1e-30 in float32'
  );
  const magnitudeX =
    Math.abs(originX) + grid.width * Math.abs(columnX) + grid.height * Math.abs(rowX);
  const magnitudeY =
    Math.abs(originY) + grid.width * Math.abs(columnY) + grid.height * Math.abs(rowY);
  validateRequirement(
    id,
    Math.max(magnitudeX, magnitudeY) <= GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE,
    `grid.affine coordinate magnitude must be at most ${GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE}`
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  return cellCount;
}

/**
 * Packs `[time, massTolerance]`, followed for rasters by the six affine coefficients in grid order.
 * On replay, keep the same raster grid and update the first two words.
 */
export function getGPUTransportMorphParameterValues(
  settings: GPUTransportMorphSettings,
  destination?: Float32Array
): Float32Array {
  const id = TRANSPORT_MORPH_OPERATION;
  const {time, grid, massTolerance = 1e-5} = settings;
  validateRequirement(
    id,
    Number.isFinite(time) && time >= 0 && time <= 1,
    'time must be in [0, 1]'
  );
  validateRequirement(
    id,
    massTolerance >= 0 && Number.isFinite(Math.fround(massTolerance)),
    'massTolerance must be non-negative and finite in float32'
  );
  const length = grid
    ? GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH
    : GPU_TRANSPORT_MORPH_PARAMETER_LENGTH;
  const values = destination ?? new Float32Array(length);
  validateRequirement(
    id,
    values.length >= length,
    `parameter destination must hold at least ${length} float32 values`
  );
  values.set([time, massTolerance], 0);
  if (grid) values.set(grid.affine, GPU_TRANSPORT_MORPH_PARAMETER_LENGTH);
  return values;
}

/**
 * Interpolates a source vertex and its barycentric target in a common projected display frame.
 * Pass the barycentric destination for the vertex's source row. Time must be in [0, 1].
 */
export function interpolateTransportMorphProjection(
  sourcePosition: readonly [number, number],
  barycentricPosition: readonly [number, number],
  time: number
): [number, number] {
  validateRequirement(
    TRANSPORT_MORPH_OPERATION,
    Number.isFinite(time) && time >= 0 && time <= 1,
    'time must be in [0, 1]'
  );
  return [
    (1 - time) * sourcePosition[0] + time * barycentricPosition[0],
    (1 - time) * sourcePosition[1] + time * barycentricPosition[1]
  ];
}

/**
 * Applies one transport row to coordinates in a display projection, then morphs the source vertex.
 * `targetRows` addresses `projectedTargetPositions` and shares the order of `weights`. Supply all
 * positive plan entries for the source row. An empty or zero-mass row returns undefined.
 */
export function projectTransportMorphRow(
  projectedSourcePosition: readonly [number, number],
  projectedTargetPositions: readonly (readonly [number, number])[],
  targetRows: ArrayLike<number>,
  weights: ArrayLike<number>,
  time: number
): [number, number] | undefined {
  const id = TRANSPORT_MORPH_OPERATION;
  validateRequirement(
    id,
    targetRows.length === weights.length,
    'weights must supply one value per targetRows entry'
  );
  let mass = 0;
  let meanX = 0;
  let meanY = 0;
  for (let index = 0; index < weights.length; index++) {
    const weight = weights[index];
    validateRequirement(
      id,
      Number.isFinite(weight) && weight >= 0 && weight <= GPU_TRANSPORT_MORPH_MAXIMUM_MASS,
      `weights[${index}] must be finite and in [0, ${GPU_TRANSPORT_MORPH_MAXIMUM_MASS}]`
    );
    if (weight === 0) continue;
    const targetRow = targetRows[index];
    validateRequirement(
      id,
      Number.isInteger(targetRow) && targetRow >= 0 && targetRow < projectedTargetPositions.length,
      `targetRows[${index}] must index projectedTargetPositions`
    );
    const [coordinateX, coordinateY] = projectedTargetPositions[targetRow];
    validateRequirement(
      id,
      Number.isFinite(coordinateX) && Number.isFinite(coordinateY),
      `projectedTargetPositions[${targetRow}] must contain two finite coordinates`
    );
    const combinedMass = mass + weight;
    const previousShare = mass / combinedMass;
    const addedShare = weight / combinedMass;
    meanX = previousShare * meanX + addedShare * coordinateX;
    meanY = previousShare * meanY + addedShare * coordinateY;
    mass = combinedMass;
  }
  if (mass === 0) return undefined;
  return interpolateTransportMorphProjection(projectedSourcePosition, [meanX, meanY], time);
}
