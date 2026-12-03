// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type GPUInstanceDeduplicationParameters = {
  /** Strict for hard NMS and mask merging. Inclusive for linear Soft-NMS. */
  intersectionOverUnionThreshold: number;
  /** Inclusive soft-NMS score floor. Defaults to 0.001. Ignored by hard NMS and mask merging. */
  minimumScore?: number;
  /** Positive normal float32 Gaussian decay scale. Defaults to 0.5. Only used by Gaussian NMS. */
  gaussianSigma?: number;
};

export const INSTANCE_DEDUPLICATION_PARAMETER_LENGTH = 3;
export const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export function getGPUInstanceDeduplicationParameterValues(
  options: GPUInstanceDeduplicationParameters
): Float32Array {
  const {intersectionOverUnionThreshold, minimumScore = 0.001, gaussianSigma = 0.5} = options;
  const id = 'instance-deduplication';
  validateFiniteNumber(id, 'intersectionOverUnionThreshold', intersectionOverUnionThreshold, 0, 1);
  validateRequirement(
    id,
    intersectionOverUnionThreshold >= 0 && intersectionOverUnionThreshold <= 1,
    'intersectionOverUnionThreshold must be in [0, 1] before float32 encoding'
  );
  validateFiniteNumber(id, 'minimumScore', minimumScore, 0);
  validateFiniteNumber(id, 'gaussianSigma', gaussianSigma, MINIMUM_NORMAL_FLOAT32);
  return new Float32Array([intersectionOverUnionThreshold, minimumScore, gaussianSigma]);
}
