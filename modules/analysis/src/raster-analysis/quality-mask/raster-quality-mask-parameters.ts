// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_QUALITY_MASK_ID = 'raster-quality-mask';

/** Keeps each packed cell plane within a portable 128 MiB storage binding. */
export const MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT = getCoreBindingElementLimit(
  Uint32Array.BYTES_PER_ELEMENT
);

/** Largest integer represented by a raw uint32 flag word or mask. */
export const MAXIMUM_RASTER_QUALITY_FLAG_WORD = 0xffffffff;
export const RASTER_QUALITY_REQUIRED_BITS_WORD = 0;
export const RASTER_QUALITY_REJECTED_BITS_WORD = 1;
export const GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH = 2;

export type GPURasterQualityMaskSettings = {
  /** Every selected bit must be set. Defaults to zero. */
  requiredBits?: number;
  /** Every selected bit must be clear. Defaults to zero. */
  rejectedBits?: number;
};

/** Packs two unsigned bit masks for a caller-owned uint32 GPUParameterBuffer. */
export function getGPURasterQualityMaskParameterValues({
  requiredBits = 0,
  rejectedBits = 0
}: GPURasterQualityMaskSettings = {}): Uint32Array {
  validateCapacity(
    RASTER_QUALITY_MASK_ID,
    'requiredBits',
    requiredBits,
    0,
    MAXIMUM_RASTER_QUALITY_FLAG_WORD
  );
  validateCapacity(
    RASTER_QUALITY_MASK_ID,
    'rejectedBits',
    rejectedBits,
    0,
    MAXIMUM_RASTER_QUALITY_FLAG_WORD
  );
  validateRequirement(
    RASTER_QUALITY_MASK_ID,
    (requiredBits & rejectedBits) === 0,
    'requiredBits and rejectedBits must be disjoint'
  );
  const words = new Uint32Array(GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH);
  words[RASTER_QUALITY_REQUIRED_BITS_WORD] = requiredBits;
  words[RASTER_QUALITY_REJECTED_BITS_WORD] = rejectedBits;
  return words;
}
