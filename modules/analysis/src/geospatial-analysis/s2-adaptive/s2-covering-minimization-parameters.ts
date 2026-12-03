// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {CPU_S2_COVERING_MAXIMUM_LEVEL} from './cpu-s2-covering-geometry';
import {
  MAXIMUM_S2_COVERING_MINIMIZATION_CELLS,
  type S2CoveringMinimizationOptions
} from './cpu-s2-covering-minimization-operation';

/** Bounds the reference kernel's ordered scan at each of the 30 possible parent levels. */
export const MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY = 4096;

/** @internal Named outputs shared by the view and operation forms. */
export const S2_COVERING_MINIMIZATION_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'approximation',
  'inputIncomplete',
  'invalidCount'
] as const;

/** @internal Resolve shape options from the caller's construction snapshot. */
export function validateGPUS2CoveringMinimizationOptions(options: S2CoveringMinimizationOptions) {
  const {
    id = 's2-covering-minimization',
    inputCapacity,
    maximumCellCount,
    minimumLevel = 0,
    mode
  } = options;
  validateCapacity(
    id,
    'inputCapacity',
    inputCapacity,
    1,
    MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY
  );
  validateCapacity(
    id,
    'maximumCellCount',
    maximumCellCount,
    0,
    MAXIMUM_S2_COVERING_MINIMIZATION_CELLS
  );
  validateCapacity(id, 'minimumLevel', minimumLevel, 0, CPU_S2_COVERING_MAXIMUM_LEVEL);
  validateRequirement(
    id,
    mode === 'interior' || mode === 'exterior',
    "mode must be 'interior' or 'exterior'"
  );
  return {id, inputCapacity, maximumCellCount, minimumLevel, mode};
}
