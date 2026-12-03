// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64ify} from '@luma.gl/shaders';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {VariogramModel} from '../../dataframe-analysis/pair-statistics/variogram-model';
import {validateParameterTarget, validateRasterGrid} from '../raster-band-utils';

/** Codes written to the caller's per-cell provenance plane. */
export const GPU_RASTER_FILL_PROVENANCE_CODES = Object.freeze({
  unfilled: 0,
  observed: 1,
  nearest: 2,
  inverseDistance: 3,
  gdalFourQuadrant: 4
});

/** Float32 parameter layout: [model code, nugget, partial sill, effective range]. */
export const GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH = 4;

/** Two double-single coefficients per world axis, followed by the two binary exponents. */
export const GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH = 10;

/** Fitted variogram with range in the affine's coordinate units. */
export type GPURasterFillProvenanceVariogram = Pick<
  VariogramModel,
  'model' | 'nugget' | 'sill' | 'range'
>;

const VARIOGRAM_MODELS = [
  'spherical',
  'exponential',
  'gaussian',
  'matern-3/2',
  'matern-5/2'
] as const;

/** Smaller values can flush to zero on the GPU. */
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** Packs optional semivariance settings for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterFillProvenanceVariogramParameterValues(
  variogram: GPURasterFillProvenanceVariogram,
  destination = new Float32Array(GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterFillProvenanceVariogramParameterValues';
  validateRequirement(
    id,
    destination.length >= GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH,
    'destination must hold at least 4 float32 values'
  );
  const {model, nugget, sill, range} = variogram;
  const modelCode = VARIOGRAM_MODELS.indexOf(model);
  validateRequirement(
    id,
    modelCode >= 0,
    'variogram.model must be spherical, exponential, gaussian, matern-3/2 or matern-5/2'
  );
  validateFiniteNumber(id, 'variogram.nugget', nugget, 0);
  validateFiniteNumber(id, 'variogram.sill', sill, 0);
  validateFiniteNumber(id, 'variogram.range', range, MINIMUM_NORMAL_FLOAT32);
  validateFiniteNumber(
    id,
    'variogram.nugget + variogram.sill',
    Math.fround(nugget) + Math.fround(sill)
  );
  destination.set([modelCode, nugget, sill, range]);
  return destination;
}

/** Largest finite value of the caller's float32 distance plane. @internal */
export const MAXIMUM_RASTER_FILL_DISTANCE = 3.4028234663852886e38;

/** Keeps coefficient packing error below one part per million for any world displacement. */
const MAXIMUM_RELATIVE_AFFINE_PACKING_ERROR = 1e-6;

/** Packs a frame's grid affine for `affineParameters` in a float32 GPUParameterBuffer.
 * Use the graph's grid dimensions, pixel interpretation and maximumDistance on every frame. */
export function getGPURasterFillProvenanceAffineParameterValues(
  grid: GPURasterMetadata,
  maximumDistance: number,
  destination = new Float32Array(GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterFillProvenanceAffineParameterValues';
  validateParameterTarget(id, destination, GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH);
  validateRasterGrid(id, grid);
  // GPURasterFillNoData uses this same bound when constructing the graph.
  validateCapacity(id, 'maximumDistance', maximumDistance, 1, 256);
  destination.set(getRasterFillProvenanceAffine(id, grid, maximumDistance));
  return destination;
}

/**
 * Packs each world coordinate's two linear coefficients as double-single values with a
 * common binary exponent for that coordinate. The origin cancels for center differences.
 * @internal
 */
export function getRasterFillProvenanceAffine(
  id: string,
  grid: GPURasterMetadata,
  maximumDistance: number
): Float32Array {
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  // A successful fill implies at least one donor in this disk. The global nearest distance
  // is no larger. The norm is convex along each column, so only the two row endpoints can
  // maximize it. Reflecting both offsets leaves the norm unchanged.
  const squaredRadius = maximumDistance ** 2;
  const lastColumnOffset = Math.min(grid.width - 1, maximumDistance);
  let maximumWorldDistance = 0;
  for (let columnOffset = 0; columnOffset <= lastColumnOffset; columnOffset++) {
    const rowOffset = Math.min(
      grid.height - 1,
      Math.floor(Math.sqrt(squaredRadius - columnOffset ** 2))
    );
    maximumWorldDistance = Math.max(
      maximumWorldDistance,
      Math.hypot(
        columnOffset * columnX + rowOffset * rowX,
        columnOffset * columnY + rowOffset * rowY
      ),
      Math.hypot(
        columnOffset * columnX - rowOffset * rowX,
        columnOffset * columnY - rowOffset * rowY
      )
    );
  }
  validateRequirement(
    id,
    maximumWorldDistance <= MAXIMUM_RASTER_FILL_DISTANCE,
    'grid.affine search extent must fit in a finite float32 over the pixel search disk'
  );
  const packed = new Float32Array(GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH);
  const normalizedCoefficients: number[] = [];
  const packingErrors: number[] = [];
  for (const [index, coefficients] of [
    [columnX, rowX],
    [columnY, rowY]
  ].entries()) {
    const magnitude = Math.max(...coefficients.map(Math.abs));
    const exponent = Math.min(1023, Math.floor(Math.log2(magnitude)));
    const scale = 2 ** exponent;
    for (const [coefficientIndex, coefficient] of coefficients.entries()) {
      const normalized = coefficient / scale;
      const offset = index * 4 + coefficientIndex * 2;
      fp64ify(normalized, packed, offset);
      validateRequirement(
        id,
        Number.isFinite(packed[offset]) &&
          (coefficient === 0 || Math.abs(packed[offset]) >= MINIMUM_NORMAL_FLOAT32),
        'grid.affine linear coefficients must remain finite and normal after per-axis scaling'
      );
      normalizedCoefficients.push(normalized);
      packingErrors.push(normalized - packed[offset] - packed[offset + 1]);
    }
    packed[8 + index] = exponent;
  }
  const [normalizedColumnX, normalizedRowX, normalizedColumnY, normalizedRowY] =
    normalizedCoefficients;
  const [columnErrorX, rowErrorX, columnErrorY, rowErrorY] = packingErrors;
  const determinant = normalizedColumnX * normalizedRowY - normalizedRowX * normalizedColumnY;
  // The Frobenius norm of (packedAffine - affine) * inverse(affine) bounds the
  // relative error for every displacement, including near cancellation.
  const scaleDifference = packed[8] - packed[9];
  const mixedErrorX = rowErrorX * normalizedColumnX - columnErrorX * normalizedRowX;
  const mixedErrorY = columnErrorY * normalizedRowY - rowErrorY * normalizedColumnY;
  const relativeError = Math.hypot(
    (columnErrorX * normalizedRowY - rowErrorX * normalizedColumnY) / determinant,
    mixedErrorX === 0 ? 0 : (mixedErrorX / determinant) * 2 ** scaleDifference,
    mixedErrorY === 0 ? 0 : (mixedErrorY / determinant) * 2 ** -scaleDifference,
    (rowErrorY * normalizedColumnX - columnErrorY * normalizedRowX) / determinant
  );
  validateRequirement(
    id,
    relativeError <= MAXIMUM_RELATIVE_AFFINE_PACKING_ERROR,
    `grid.affine relative displacement error after double-single packing must be at most ${MAXIMUM_RELATIVE_AFFINE_PACKING_ERROR}`
  );
  if (grid.width > 1 || grid.height > 1) {
    // The smallest singular value is at least |det(A)| / ||A||_F. Factor out the
    // larger axis scale before taking the norm to avoid overflowing or underflowing it.
    const largestExponent = Math.max(packed[8], packed[9]);
    const columnRowScaleX = 2 ** (packed[8] - largestExponent);
    const columnRowScaleY = 2 ** (packed[9] - largestExponent);
    const minimumWorldDistance =
      grid.width === 1
        ? Math.hypot(rowX, rowY)
        : grid.height === 1
          ? Math.hypot(columnX, columnY)
          : (Math.abs(determinant) /
              Math.hypot(
                normalizedColumnX * columnRowScaleX,
                normalizedRowX * columnRowScaleX,
                normalizedColumnY * columnRowScaleY,
                normalizedRowY * columnRowScaleY
              )) *
            2 ** Math.min(packed[8], packed[9]);
    validateRequirement(
      id,
      minimumWorldDistance * (1 - relativeError) >= MINIMUM_NORMAL_FLOAT32,
      'grid.affine minimum displacement bound must be at least the smallest normal float32'
    );
  }
  return packed;
}
