// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const PARTITION_WINDOWS_ID = 'partition-windows';

// At most 20 exact-prefix passes and 44 MiB per packed prefix buffer.
export const PARTITION_WINDOWS_MAXIMUM_ROW_COUNT = 2 ** 20;
export const PARTITION_WINDOW_PARAMETER_WORD_COUNT = 2;

// In units of 2^-149 a finite binary32 has magnitude below 2^277. At most 2^20
// rows put the magnitude below 2^297, which fits in a signed 320-bit accumulator.
export const PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT = 10;
// One additional word records whether the partial frame contains a finite value.
export const PARTITION_WINDOW_PREFIX_WORD_COUNT = PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT + 1;

/** Pack the per-frame uint32 [lagOffset, leadOffset] parameter view. Both default to one. */
export function getGPUPartitionWindowParameterValues(lagOffset = 1, leadOffset = 1): Uint32Array {
  validateCapacity(PARTITION_WINDOWS_ID, 'lagOffset', lagOffset, 0);
  validateCapacity(PARTITION_WINDOWS_ID, 'leadOffset', leadOffset, 0);
  return new Uint32Array([lagOffset, leadOffset]);
}
