// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from '../operations/splat-limits';

export const SPLAT_FEATURE_LIFTING_ID = 'gpu-splat-feature-lifting';

/** Word indices in the float32 settings view. */
export const SPLAT_FEATURE_LIFTING_PARAMETER_WORDS = {
  minimumAlpha: 0,
  minimumSimilarity: 1,
  minimumMaskVote: 2,
  maskLogitThreshold: 3
} as const;

/** Words in the packed per-frame settings view. */
export const GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH = 4;

/** Bounds fixed-point weighted feature terms while preserving precision for typical embeddings. */
export const GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE = 65536;

/** Thresholds for compositing and classification. */
export type GPUSplatFeatureLiftingSettings = {
  /** Alpha acceptance cutoff in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Inclusive cosine cutoff in [-1, 1]. Defaults to 0.5. */
  minimumSimilarity?: number;
  /** Inclusive foreground vote fraction in [0, 1]. Defaults to 0.5. */
  minimumMaskVote?: number;
  /** A finite mask logit votes foreground strictly above this threshold. Defaults to zero. */
  maskLogitThreshold?: number;
};

/** Packs [minimumAlpha, minimumSimilarity, minimumMaskVote, maskLogitThreshold]. */
export function getGPUSplatFeatureLiftingParameterValues(
  settings: GPUSplatFeatureLiftingSettings = {},
  id = SPLAT_FEATURE_LIFTING_ID
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumSimilarity = settings.minimumSimilarity ?? 0.5;
  const minimumMaskVote = settings.minimumMaskVote ?? 0.5;
  const maskLogitThreshold = settings.maskLogitThreshold ?? 0;
  validateFiniteNumber(id, 'minimumAlpha', minimumAlpha, 0, 1);
  validateFiniteNumber(id, 'minimumSimilarity', minimumSimilarity, -1, 1);
  validateFiniteNumber(id, 'minimumMaskVote', minimumMaskVote, 0, 1);
  validateFiniteNumber(id, 'maskLogitThreshold', maskLogitThreshold);
  return Float32Array.of(minimumAlpha, minimumSimilarity, minimumMaskVote, maskLogitThreshold);
}
