// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT} from '../../../analysis-core/adaptive-time-step/adaptive-time-step-parameters';
import {GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT} from '../terrain-surface-runoff-parameters';

export const SHALLOW_WATER_RUNOFF_OPERATION = 'GPUTerrainShallowWaterRunoff';

/** Bound the command graph to the Tier A step budget plus one full allocation of retry slots. */
export const GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_ITERATIONS =
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT + GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT;
export const GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_RETRIES =
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT;

export const MASS_BALANCE_FIELDS = [
  'initialStorage',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'stored',
  'residual'
] as const;

export const TRIAL_LEDGER_FIELDS = ['rainIn', 'infiltrationLoss', 'outflow', 'residual'] as const;
export const SHALLOW_WATER_STATUS_WORDS = [
  'complete',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'validity',
  'cflExceeded',
  'rejectionCount',
  'retryLimitReached',
  'minimumDurationReached'
] as const;
export const SHALLOW_WATER_STATUS_FIELDS = [
  ...SHALLOW_WATER_STATUS_WORDS,
  'simulatedTime',
  'lastTimeStep',
  'massBalance'
] as const;

// Flat scalar storage avoids padding and matches getWGSLKernelBinding's component indexing.
export const ACCEPTED_CELL_WORD_COUNT = 5; // depth, remainder, column and row momentum, maximum depth
export const PREDICTED_CELL_WORD_COUNT = 16; // west, east, north, south, each a depth pair and two momenta
export const TRIAL_FACE_WORD_COUNT = 5; // discharge, first/second corrected normal flux, tangent, speed
export const TRIAL_CELL_WORD_COUNT = 10; // accepted cell words, four ledger increments, refusal code
export const TRIAL_SUMMARY_WORD_COUNT = 5; // stored volume, then the four accumulated ledger terms
export const SHALLOW_WATER_CONTROL_WORD_COUNT = 12; // six runoff words and six rollback words
