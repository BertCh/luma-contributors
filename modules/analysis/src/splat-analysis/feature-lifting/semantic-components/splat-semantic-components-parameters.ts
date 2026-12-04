// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const SPLAT_SEMANTIC_COMPONENTS_ID = 'gpu-splat-semantic-components';

/** Component ID for a row excluded by the mask, validity or semantic rule. */
export const GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID = 0xffffffff;

/** One packed float32 word for the inclusive score cutoff. */
export const GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH = 1;

// Normal numbers and signed zeros compare consistently on float32 shader implementations.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** Runtime settings for grouping by lifted score. */
export type GPUSplatSemanticComponentsSettings = {
  /** Inclusive normal float32 cutoff in [-1, 1], or either signed zero. Defaults to 0.5. */
  minimumSimilarity?: number;
};

/** Packs the inclusive score cutoff for a replayable parameters view. */
export function getGPUSplatSemanticComponentsParameterValues(
  settings: GPUSplatSemanticComponentsSettings = {},
  id = SPLAT_SEMANTIC_COMPONENTS_ID
): Float32Array {
  const minimumSimilarity = settings.minimumSimilarity ?? 0.5;
  validateFiniteNumber(id, 'minimumSimilarity', minimumSimilarity, -1, 1);
  const packedMinimumSimilarity = Math.fround(minimumSimilarity);
  validateRequirement(
    id,
    packedMinimumSimilarity === 0 || Math.abs(packedMinimumSimilarity) >= MINIMUM_NORMAL_FLOAT32,
    'minimumSimilarity must encode a normal float32 in [-1, 1] or zero'
  );
  return Float32Array.of(packedMinimumSimilarity);
}
