// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getTypedArrayName,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Bounds weighted spatial distances and four squared feature differences well below f32 overflow. */
export const MAXIMUM_SUPERPIXEL_MAGNITUDE = 2 ** 50;

/** Four channels fit a single workgroup reduction vector. */
export const MAXIMUM_SUPERPIXEL_FEATURE_COUNT = 4;
/** Packed float32 layout: compactness followed by four [has nodata, nodata value] pairs. */
export const GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH = 1 + 2 * MAXIMUM_SUPERPIXEL_FEATURE_COUNT;
/** A center gathers at most (3 * 32)^2 cells per update. */
export const MAXIMUM_SUPERPIXEL_SEED_SPACING = 32;
/** At spacing 32, the smallest accepted nonzero spatial weight is the minimum normal f32. */
export const MINIMUM_SUPERPIXEL_POSITIVE_COMPACTNESS = 2 ** -58;
/** At one cell per seed, six float32 words per seed fit the core storage binding limit. */
export const MAXIMUM_SUPERPIXEL_CELL_COUNT = 2 ** 22;
/** Bounds the number of command nodes declared by either unrolled stage. */
export const MAXIMUM_SUPERPIXEL_ITERATIONS = 64;
export const DEFAULT_SUPERPIXEL_ITERATIONS = 10;
export const DEFAULT_SUPERPIXEL_CONNECTIVITY_ITERATIONS = 32;

export const SUPERPIXEL_WORKGROUP_SIZE = 64;
/** Two 16-byte partials per lane and one shared atomic, rounded up to 16 bytes by WebGPU. */
export const SUPERPIXEL_WORKGROUP_STORAGE_BYTES = 32 * SUPERPIXEL_WORKGROUP_SIZE + 16;
/** Center records hold [column offset, row offset, feature 0, feature 1, feature 2, feature 3]. */
export const SUPERPIXEL_CENTER_WORDS = 6;
/** Iteration state holds [parametersValid, converged, iterationCount, changed]. */
export const SUPERPIXEL_STATE_WORDS = 4;

export type GPURasterSuperpixelsParameters = {
  /** Spatial weight is (compactness / seedSpacing)^2. Accepts zero or [2^-58, 2^50]. */
  compactness: number;
  /** Raw nodata sentinels in band order. Missing entries and NaN disable sentinel comparison. */
  noDataValues?: readonly (number | undefined)[];
};

/** Packs compactness and raw nodata metadata for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterSuperpixelsParameterValues(
  parameters: GPURasterSuperpixelsParameters,
  destination = new Float32Array(GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterSuperpixelsParameterValues';
  validateRequirement(
    id,
    getTypedArrayName(destination) === 'Float32Array',
    'destination must be a Float32Array'
  );
  validateParameterTarget(id, destination, GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH);
  const {compactness, noDataValues = []} = parameters;
  const packedCompactness = typeof compactness === 'number' ? Math.fround(compactness) : NaN;
  validateRequirement(
    id,
    compactness === 0 ||
      (packedCompactness >= MINIMUM_SUPERPIXEL_POSITIVE_COMPACTNESS &&
        packedCompactness <= MAXIMUM_SUPERPIXEL_MAGNITUDE),
    'compactness must be zero or a finite float32 in [2^-58, 2^50]'
  );
  validateRequirement(id, Array.isArray(noDataValues), 'noDataValues must be an array');
  const noDataCount = noDataValues.length;
  validateCapacity(id, 'noDataValues length', noDataCount, 0, MAXIMUM_SUPERPIXEL_FEATURE_COUNT);
  const sentinels = Array.from({length: noDataCount}, (_, bandIndex) => {
    const value = noDataValues[bandIndex];
    if (value === undefined || Number.isNaN(value)) return undefined;
    validateFiniteNumber(id, `noDataValues[${bandIndex}]`, value);
    return value;
  });
  destination[0] = compactness;
  for (let bandIndex = 0; bandIndex < MAXIMUM_SUPERPIXEL_FEATURE_COUNT; bandIndex++) {
    const value = sentinels[bandIndex];
    const flagWord = getSuperpixelNoDataFlagWord(bandIndex);
    destination[flagWord] = Number(value !== undefined);
    destination[flagWord + 1] = value ?? 0;
  }
  return destination;
}

export function getSuperpixelNoDataFlagWord(bandIndex: number): number {
  return 1 + 2 * bandIndex;
}
