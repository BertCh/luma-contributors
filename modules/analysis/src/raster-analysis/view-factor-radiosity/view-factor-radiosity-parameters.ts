// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {resolveGPURasterContext} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const VIEW_FACTOR_HITS_ID = 'gpu-view-factor-hits';
export const RADIOSITY_SOLVE_ID = 'gpu-radiosity-solve';

/** Leaves room for four non-hit outcome codes in the packed uint32 sort keys. */
export const GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT = 65534;

/** Bounds the sample fold and the maximum supported CSR row length. */
export const GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT = 8192;

/** Bounds raw sort scratch to 16 MiB per ray column and total counts to uint32. */
export const GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT = 4194304;

/** Bounds the DDA work of a single ray. */
export const GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS = 4096;

/** Bounds the combined payload of the two CSR hit columns (eight bytes per hit). */
export const GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES = 8 * GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT;

/** Bounds the number of unrolled Jacobi updates in the graph. */
export const GPU_RADIOSITY_MAXIMUM_ITERATIONS = 128;

/** Seed followed by float32 bits for column size, row size, scale and raw no-data value. */
export const GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH = 5;

/** One caller-updatable float32 absolute residual tolerance. */
export const GPU_RADIOSITY_SOLVE_PARAMETER_LENGTH = 1;

/** Keeps DDA distances and area products in a normal, finite float32 working range. */
export const MINIMUM_CELL_SIZE = 1e-12;
export const MAXIMUM_CELL_SIZE = 1e12;
export const MAXIMUM_SCALED_ELEVATION = 1e12;

export const RADIOSITY_PHILOX_PURPOSE = PHILOX_PURPOSES.viewFactorRays.id;

/** Live sampling seed and raster-band calibration. A constant height offset cancels. */
export type GPUViewFactorHitsSettings = {
  seed?: number;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

/** Packs the same-shape raster's affine, the band calibration and a uint32 Monte Carlo seed. */
export function getGPUViewFactorHitsParameterValues(
  grid: GPURasterMetadata,
  settings: GPUViewFactorHitsSettings = {}
): Uint32Array {
  const seed = settings.seed ?? 0;
  validateCapacity(VIEW_FACTOR_HITS_ID, 'seed', seed, 0, 0xffffffff);
  const [columnSize, rowSize] = getViewFactorCellSizes(VIEW_FACTOR_HITS_ID, grid);
  const [scale, noDataValue] = getViewFactorBandSettings(VIEW_FACTOR_HITS_ID, settings);
  const values = new Uint32Array(
    Float32Array.of(0, columnSize, rowSize, scale, noDataValue).buffer
  );
  values[0] = seed;
  return values;
}

export function getViewFactorBandSettings(
  id: string,
  settings: Omit<GPUViewFactorHitsSettings, 'seed'>
): readonly [scale: number, noDataValue: number] {
  const scale = Math.fround(settings.scale ?? 1);
  const noDataValue = Math.fround(settings.noDataValue ?? NaN);
  validateRequirement(
    id,
    Number.isFinite(scale) && Math.abs(scale) >= 2 ** -126,
    'elevation.scale must be a normal, finite, nonzero float32'
  );
  validateRequirement(
    id,
    Number.isFinite(Math.fround(settings.offset ?? 0)),
    'elevation.offset must be finite in float32'
  );
  validateRequirement(
    id,
    Number.isFinite(noDataValue) || Number.isNaN(noDataValue),
    'elevation.noDataValue must be finite in float32 or NaN'
  );
  return [scale, noDataValue];
}

export const VIEW_FACTOR_PARAMETERS_WGSL = /* wgsl */ `
fn cellSizes() -> vec2f {
  return vec2f(bitcast<f32>(parameters[parametersOffset + 1u]),
    bitcast<f32>(parameters[parametersOffset + 2u]));
}

fn elevationScale() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}

fn rawNoDataBits() -> u32 {
  return parameters[parametersOffset + 4u];
}
`;

/** Packs the absolute infinity-norm residual tolerance for a float32 GPUParameterBuffer. */
export function getGPURadiositySolveParameterValues(tolerance = 1e-5): Float32Array {
  const packed = Math.fround(tolerance);
  validateRequirement(
    RADIOSITY_SOLVE_ID,
    Number.isFinite(packed) && tolerance >= 0,
    'tolerance must be nonnegative and finite in float32'
  );
  return Float32Array.of(packed);
}

/** This DSM traces in local grid axes. Translation and the signs of the axes cancel there. */
export function getViewFactorCellSizes(
  id: string,
  grid: GPURasterMetadata
): readonly [number, number] {
  const {georeference} = resolveGPURasterContext(id, {
    grid,
    localOrigin: [grid.affine[2], grid.affine[5]]
  });
  validateRequirement(
    id,
    grid.affine[1] === 0 && grid.affine[3] === 0,
    'grid.affine must be axis-aligned in uniform native units'
  );
  const columnSize = Math.fround(georeference.cellSize[0]);
  const rowSize = Math.fround(georeference.cellSize[1]);
  validateRequirement(
    id,
    [columnSize, rowSize].every(
      size => size >= Math.fround(MINIMUM_CELL_SIZE) && size <= Math.fround(MAXIMUM_CELL_SIZE)
    ),
    `grid.affine cell sizes must lie in [${MINIMUM_CELL_SIZE}, ${MAXIMUM_CELL_SIZE}] in float32`
  );
  return [columnSize, rowSize];
}
