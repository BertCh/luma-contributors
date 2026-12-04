// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Limits the exponential subset table to ten interior stops. */
export const GPU_NETWORK_STOP_TOUR_MAXIMUM_EXACT_STOP_COUNT = 12;
/** Limits exhaustive parallel reversal evaluation to a 128 by 128 position grid. */
export const GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT = 128;
/** Bounds the number of scoring and selection passes in the graph. */
export const GPU_NETWORK_STOP_TOUR_MAXIMUM_ITERATIONS = 16;
/** Bounds host exact search to a memoized subset problem with at most 14 interior stops. */
export const CPU_NETWORK_STOP_TOUR_MAXIMUM_EXACT_STOP_COUNT = 16;
// The CPU scorer materializes one JavaScript array entry per matrix cell.
const CPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT = 65535;
// Iteration counts are published as one uint32 regardless of backend.
const STOP_TOUR_MAXIMUM_REPORTED_ITERATIONS = 0xffffffff;

/** Exhaustive subset optimization or bounded best-improvement interior reversal. */
export type GPUNetworkStopTourMethod = 'exact' | 'two-opt';

export const STOP_TOUR_OPERATION = 'GPUNetworkStopTour';
export const STOP_TOUR_DEFAULT_ID = 'network-stop-tour';
export const STOP_TOUR_NONE = 0xffffffff;
export const STOP_TOUR_REDUCTION_FAN_IN = 16;
// A finite binary32 occupies at most 277 bits in units of 2^-149. At most 127 arcs
// add seven more bits. The last word of each record stores its next stop or move key.
export const STOP_TOUR_SUM_WORD_COUNT = 9;
export const STOP_TOUR_RECORD_WORD_COUNT = STOP_TOUR_SUM_WORD_COUNT + 1;
export const STOP_TOUR_STATE_WORD_COUNT = 3 + STOP_TOUR_RECORD_WORD_COUNT;

function resolveStopTourMethod(
  id: string,
  methodValue: GPUNetworkStopTourMethod | undefined,
  iterationValue: number | undefined,
  hasInitialOrder: boolean
) {
  const method = methodValue ?? 'exact';
  validateRequirement(
    id,
    method === 'exact' || method === 'two-opt',
    "method must be 'exact' or 'two-opt'"
  );
  validateRequirement(
    id,
    method === 'two-opt' || iterationValue === undefined,
    "maximumIterations is supported only with method 'two-opt'"
  );
  validateRequirement(
    id,
    method === 'two-opt' || !hasInitialOrder,
    "initialOrder is supported only with method 'two-opt'"
  );
  return method;
}

export function resolveGPUStopTourOptions(
  id: string,
  stopCount: number,
  methodValue: GPUNetworkStopTourMethod | undefined,
  iterationValue: number | undefined,
  hasInitialOrder: boolean
) {
  const method = resolveStopTourMethod(id, methodValue, iterationValue, hasInitialOrder);
  validateCapacity(
    id,
    'stopCount (matrix.rowCount)',
    stopCount,
    2,
    method === 'exact'
      ? GPU_NETWORK_STOP_TOUR_MAXIMUM_EXACT_STOP_COUNT
      : GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT
  );
  const maximumIterations = method === 'exact' ? 0 : (iterationValue ?? 8);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    GPU_NETWORK_STOP_TOUR_MAXIMUM_ITERATIONS
  );
  return {method, maximumIterations};
}

export function resolveCPUStopTourOptions(
  id: string,
  stopCount: number,
  methodValue: GPUNetworkStopTourMethod | undefined,
  iterationValue: number | undefined,
  hasInitialOrder: boolean
) {
  const method = resolveStopTourMethod(id, methodValue, iterationValue, hasInitialOrder);
  validateCapacity(
    id,
    'stopCount (matrix.rowCount)',
    stopCount,
    2,
    method === 'exact'
      ? CPU_NETWORK_STOP_TOUR_MAXIMUM_EXACT_STOP_COUNT
      : CPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT
  );
  const maximumIterations = method === 'exact' ? 0 : (iterationValue ?? 8);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    STOP_TOUR_MAXIMUM_REPORTED_ITERATIONS
  );
  return {method, maximumIterations};
}

export function getStopTourReductionLevels(stopCount: number): number[] {
  const levels = [stopCount * stopCount];
  while (levels[levels.length - 1] > 1) {
    levels.push(Math.ceil(levels[levels.length - 1] / STOP_TOUR_REDUCTION_FAN_IN));
  }
  return levels;
}
