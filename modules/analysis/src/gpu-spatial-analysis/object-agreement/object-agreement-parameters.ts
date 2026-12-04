// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_AGREEMENT_ID = 'object-agreement';

/** Matches reconciliation's per-side capacity and bounds exact integer scoring totals. */
export const GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT = 16384;

/** One float32 word containing the exclusive IoU threshold. */
export const GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH = 1;

export type GPUObjectAgreementParameters = {
  /** A supplied match qualifies when its stored IoU is strictly greater than this threshold. */
  intersectionOverUnionThreshold: number;
};

/** Packs the threshold for GPUParameterBuffer or an existing packed parameter view. */
export function getGPUObjectAgreementParameterValues({
  intersectionOverUnionThreshold
}: GPUObjectAgreementParameters): Float32Array {
  validateFiniteNumber(
    OBJECT_AGREEMENT_ID,
    'intersectionOverUnionThreshold',
    intersectionOverUnionThreshold,
    0,
    1
  );
  return Float32Array.of(intersectionOverUnionThreshold);
}
