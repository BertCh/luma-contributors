// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUInstanceDeduplicationParameterValues,
  INSTANCE_DEDUPLICATION_PARAMETER_LENGTH,
  MINIMUM_NORMAL_FLOAT32
} from '../instance-deduplication/instance-deduplication-parameters';

/** Bounds the number of full MobileSAM encoders in one recipe. */
export const MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT = 4;
/** Bounds the number of MobileSAM decoders and the dense cross-tile mask matching table. */
export const MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT = 8;
export const INSTANCE_SEGMENTATION_ID = 'instance-segmentation-recipe';
export const INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD = INSTANCE_DEDUPLICATION_PARAMETER_LENGTH;
/** Three words in the deduplication layout, followed by the mask-logit threshold. */
export const INSTANCE_SEGMENTATION_PARAMETER_LENGTH = INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD + 1;

export type GPUInstanceSegmentationSettings = {
  /** Mask-overlap IoU must strictly exceed this threshold, in [0, 1]. */
  intersectionOverUnionThreshold: number;
  /** Strict logit cutoff. Defaults to 0. Its float32 encoding must be zero or finite and normal. */
  maskLogitThreshold?: number;
};

/** Packs replayable thresholds for the recipe. */
export function getGPUInstanceSegmentationParameterValues(
  settings: GPUInstanceSegmentationSettings
): Float32Array {
  const id = INSTANCE_SEGMENTATION_ID;
  const {intersectionOverUnionThreshold, maskLogitThreshold = 0} = settings;
  validateFiniteNumber(id, 'intersectionOverUnionThreshold', intersectionOverUnionThreshold, 0, 1);
  validateRequirement(
    id,
    intersectionOverUnionThreshold >= 0 && intersectionOverUnionThreshold <= 1,
    'intersectionOverUnionThreshold must be in [0, 1] before float32 encoding'
  );
  validateFiniteNumber(id, 'maskLogitThreshold', maskLogitThreshold);
  const packedMaskThreshold = Math.fround(maskLogitThreshold);
  validateRequirement(
    id,
    packedMaskThreshold === 0 || Math.abs(packedMaskThreshold) >= MINIMUM_NORMAL_FLOAT32,
    'maskLogitThreshold must encode as zero or a normal float32 value'
  );
  const values = new Float32Array(INSTANCE_SEGMENTATION_PARAMETER_LENGTH);
  values.set(getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold}));
  values[INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD] = packedMaskThreshold;
  return values;
}
