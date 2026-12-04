// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const DYNAMIC_PANEL_ID = 'dynamic-spatial-panel-regression';

// Bound the reference-tier factorization, panel stride and CSR traversal.
export const DYNAMIC_PANEL_MAXIMUM_ROW_COUNT = 512;
export const DYNAMIC_PANEL_MAXIMUM_PERIOD_COUNT = 16;
export const DYNAMIC_PANEL_MAXIMUM_EDGE_CAPACITY = 2048;
// The GPU solves an at most 8-by-8 instrument system and 6-by-6 projected system.
export const DYNAMIC_PANEL_MAXIMUM_PREDICTOR_COUNT = 4;
export const DYNAMIC_PANEL_MAXIMUM_INSTRUMENT_COUNT = 8;

/** Minimum squared pivot after scaling the original column to unit norm. */
export const DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO = 1e-4;

/** Maximum absolute value of each consumed float32 input to the GPU equation builder. */
export const DYNAMIC_PANEL_GPU_MAXIMUM_INPUT_MAGNITUDE = 65536;
/** Scale floor for extremely small GPU columns. */
export const DYNAMIC_PANEL_GPU_MINIMUM_COLUMN_NORM = 2 ** -32;

export const DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS = [
  'complete',
  'overflow',
  'candidateOverflow',
  'requiredCount',
  'count',
  'invalidCount'
] as const;

export const DYNAMIC_PANEL_STATUS = Object.freeze({
  OK: 0,
  INSUFFICIENT_PERIODS: 1,
  RANK_DEFICIENT_INSTRUMENTS: 2,
  UNDERIDENTIFIED: 3,
  INVALID_INPUT: 4,
  INPUT_INCOMPLETE: 5,
  NUMERICAL_FAILURE: 6
} as const);

export type DynamicPanelOptions = {
  periodCount: number;
  predictorCount: number;
  instrumentCount: number;
};

export function validateDynamicPanelOptions(
  id: string,
  options: DynamicPanelOptions,
  useGPULimits = true
): void {
  validateCapacity(
    id,
    'periodCount',
    options.periodCount,
    1,
    useGPULimits ? DYNAMIC_PANEL_MAXIMUM_PERIOD_COUNT : undefined
  );
  validateCapacity(
    id,
    'predictorCount',
    options.predictorCount,
    0,
    useGPULimits ? DYNAMIC_PANEL_MAXIMUM_PREDICTOR_COUNT : 0xffffffff - 2
  );
  validateCapacity(
    id,
    'instrumentCount',
    options.instrumentCount,
    options.predictorCount + 2,
    useGPULimits ? DYNAMIC_PANEL_MAXIMUM_INSTRUMENT_COUNT : undefined
  );
}
