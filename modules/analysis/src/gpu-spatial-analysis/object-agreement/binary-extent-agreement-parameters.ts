// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const BINARY_EXTENT_AGREEMENT_ID = 'binary-extent-agreement';

/** One uint32 word containing the event class index. */
export const GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH = 1;

/** 2^24 rows at 2^32 mass per row. The cap also keeps all sums of cells finite. */
export const GPU_BINARY_EXTENT_AGREEMENT_MAXIMUM_CELL_MASS = 2 ** 56;

export type GPUBinaryExtentAgreementParameters = {
  /** The index (0 or 1) of the event class in agreement's classOrder. */
  positiveClassIndex: number;
};

/** Packs the event class for a one-row uint32 parameter view. */
export function getGPUBinaryExtentAgreementParameterValues({
  positiveClassIndex
}: GPUBinaryExtentAgreementParameters): Uint32Array {
  validateCapacity(BINARY_EXTENT_AGREEMENT_ID, 'positiveClassIndex', positiveClassIndex, 0, 1);
  return Uint32Array.of(positiveClassIndex);
}
