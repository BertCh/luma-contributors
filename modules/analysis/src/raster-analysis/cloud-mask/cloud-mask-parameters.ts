// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const CLOUD_MASK_ID = 'raster-cloud-mask';
export const CLOUD_MASK_CLASS_COUNT = 4;
export const CLOUD_MASK_WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;
export const CLOUD_MASK_REDUCTION_WIDTH = 64;
/** Keep dispatch and tensor products within uint32 and nearest-neighbor products within uint32. */
export const MAXIMUM_CLOUD_MASK_TILE_AXIS = 2048;
/** The encoder downsamples five times. EdgeNeXt needs a nonempty /32 feature. */
export const MINIMUM_CLOUD_MASK_TILE_AXIS = 32;
/** A portable default shard size that fits one whole Fastai middle convolution. */
export const CLOUD_MASK_DEFAULT_WEIGHT_BUFFER_BYTES = 32 * 1024 ** 2;

export type RasterCloudMaskModelVersion = 2 | 3 | 4;
export type RasterCloudMaskEncoder = 'regnety_004' | 'edgenext_small';

export function validateCloudMaskModel(
  id: string,
  modelVersion: RasterCloudMaskModelVersion,
  encoder: RasterCloudMaskEncoder
) {
  validateRequirement(
    id,
    modelVersion === 2 || modelVersion === 3 || modelVersion === 4,
    'modelVersion must be 2, 3 or 4'
  );
  validateRequirement(
    id,
    encoder === 'regnety_004' || encoder === 'edgenext_small',
    'weights.encoder must be regnety_004 or edgenext_small'
  );
}

export function validateCloudMaskTile(id: string, width: number, height: number) {
  validateCapacity(
    id,
    'tileWidth',
    width,
    MINIMUM_CLOUD_MASK_TILE_AXIS,
    MAXIMUM_CLOUD_MASK_TILE_AXIS
  );
  validateCapacity(
    id,
    'tileHeight',
    height,
    MINIMUM_CLOUD_MASK_TILE_AXIS,
    MAXIMUM_CLOUD_MASK_TILE_AXIS
  );
}
