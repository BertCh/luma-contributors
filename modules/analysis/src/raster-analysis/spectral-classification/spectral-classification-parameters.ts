// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';

export type GPURasterSpectralClassificationMethod = 'minimum-distance' | 'spectral-angle';

/** Sixteen planes of this size fit in one 64 MiB float32 storage binding. */
export const MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CELLS = 2 ** 20;
/** Bounds the spectral components examined by one invocation. */
export const MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS = 16;
/** Bounds the number of class centroids examined by one invocation. */
export const MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES = 32;

export const SPECTRAL_CLASSIFICATION_STATUS_FIELDS = ['invalidCount', 'unresolvedCount'] as const;
export const SPECTRAL_CLASSIFICATION_OPERATION = 'GPURasterSpectralClassification';
export const SPECTRAL_CLASSIFICATION_ID = 'raster-spectral-classification';

/** Published raster canonicalizers use 8 by 8 workgroups. */
export const SPECTRAL_RASTER_WORKGROUP_SIDE = 8;
/** Published GPUGroupAggregation uses 256 lanes even for a one-row count. */
export const SPECTRAL_GROUP_WORKGROUP_SIZE = 256;

/** One exact signed sum needs 298 bits including its sign (units of 2^-149). */
export const SPECTRAL_MEAN_DIGIT_COUNT = 38;
/** Split each class across workgroups to reduce atomic contention. */
export const SPECTRAL_MEAN_PARTITION_COUNT = 32;

export function needsSpectralBandCanonicalization(band: GPURasterBand): boolean {
  return (
    band.storage.kind !== 'buffer' ||
    band.format !== 'float32' ||
    band.noDataValue !== undefined ||
    band.scale !== undefined ||
    band.offset !== undefined
  );
}

export function getSpectralMeanDigitLength(classCount: number): number {
  return classCount * SPECTRAL_MEAN_DIGIT_COUNT * SPECTRAL_MEAN_PARTITION_COUNT;
}
