// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../../analysis-core/kernels/gpu-contributor-utils';

export const RUNOFF_ENSEMBLE_OPERATION = 'terrain-runoff-ensemble';

/** Caps the bindings retained and the number of fold passes per encoding. */
export const GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT = 128;

/** Packs one float32 depth threshold in meters for the depthThreshold view. */
export function getGPUTerrainRunoffEnsembleParameterValues(depthThreshold: number): Float32Array {
  validateFiniteNumber(RUNOFF_ENSEMBLE_OPERATION, 'depthThreshold', depthThreshold, 0);
  return Float32Array.of(depthThreshold);
}

export const RUNOFF_ENSEMBLE_MASS_FIELDS = [
  'initialStorage',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'stored',
  'residual'
] as const;

export const RUNOFF_ENSEMBLE_STATUS_WORDS = [
  'complete',
  'approximation',
  'iterationCount',
  'validity',
  'cflExceeded'
] as const;

export const RUNOFF_ENSEMBLE_SHALLOW_WATER_STATUS_WORDS = [
  'converged',
  'iterationLimitReached',
  'rejectionCount',
  'retryLimitReached',
  'minimumDurationReached'
] as const;

export const RUNOFF_ENSEMBLE_TIME_FIELDS = ['simulatedTime', 'lastTimeStep'] as const;
