// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const MINIMUM_COUNT_SUPPRESSION_ID = 'minimum-count-suppression';
export const MINIMUM_COUNT_SUPPRESSION_OPERATION = 'GPUMinimumCountSuppression';

/** Row codes written to `output.rowStatus` by {@link GPUMinimumCountSuppression}. */
export const GPU_MINIMUM_COUNT_SUPPRESSION_ROW_STATUS = Object.freeze({
  absent: 0,
  invalid: 1,
  suppressed: 2,
  published: 3
} as const);

// Thresholds use one uint32 word. Zero would disable the minimum-count rule.
const MAXIMUM_MINIMUM_PERSON_COUNT = 0xffffffff;

/**
 * Packs the threshold for a GPUParameterBuffer and derives contributor-scoped record parameters.
 * Use `GPUMinimumCountSuppression.createRecordedSubmission` to write and record the same
 * threshold when submitting a graph.
 */
export function getGPUMinimumCountSuppressionParameters(
  minimumPersonCount: number,
  id = MINIMUM_COUNT_SUPPRESSION_ID
) {
  validateCapacity(id, 'minimumPersonCount', minimumPersonCount, 1, MAXIMUM_MINIMUM_PERSON_COUNT);
  return {
    values: Uint32Array.of(minimumPersonCount),
    computationParameters: Object.freeze({
      [`${id}.countBasis`]: 'distinct-contributing-persons-per-group',
      [`${id}.minimumPersonCount`]: minimumPersonCount
    })
  };
}
