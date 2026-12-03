// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const RUNOFF_CMA_ES_ID = 'terrain-runoff-cma-es';
export const RUNOFF_MONTE_CARLO_ID = 'terrain-runoff-multilevel-monte-carlo';
export const RUNOFF_SCENARIO_OPERATION = 'TerrainRunoffScenario';

// Bound eager graph expansion and retained observation state for this first scenario.
export const MAXIMUM_RUNOFF_OBSERVATION_COUNT = 4;
export const MAXIMUM_RUNOFF_SCENARIO_CELL_COUNT = 65536;
export const MAXIMUM_RUNOFF_PATHS_PER_PHASE = 8;
export const RUNOFF_FORCING_WORD_COUNT = 2;

export type GPUTerrainRunoffForcingOptions = {
  /** Lower endpoint of the spatially uniform rainfall draw, in m/s. */
  rainfallRate: number;
  /** Width of the uniform rainfall draw, in m/s. Zero makes rainfall deterministic. */
  rainfallRateRange?: number;
};

/** Packs [rainfallRate, rainfallRateRange] for a float32 GPUParameterBuffer. */
export function getGPUTerrainRunoffForcingParameterValues({
  rainfallRate,
  rainfallRateRange = 0
}: GPUTerrainRunoffForcingOptions): Float32Array {
  validateFiniteNumber(RUNOFF_SCENARIO_OPERATION, 'rainfallRate', rainfallRate, 0);
  validateFiniteNumber(RUNOFF_SCENARIO_OPERATION, 'rainfallRateRange', rainfallRateRange, 0);
  validateFiniteNumber(
    RUNOFF_SCENARIO_OPERATION,
    'rainfallRate + rainfallRateRange',
    Math.fround(rainfallRate) + Math.fround(rainfallRateRange),
    0
  );
  return new Float32Array([rainfallRate, rainfallRateRange]);
}
