// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

/** One uint32 containing the lag in periods. */
export const GPU_STATION_STACK_LAG_PARAMETER_LENGTH = 1;

/** Packs the lag in periods for GPUStationStackLagDifference. */
export function getGPUStationStackLagParameterValues(
  lag: number,
  periodCount: number
): Uint32Array {
  const id = 'getGPUStationStackLagParameterValues';
  validateCapacity(id, 'periodCount', periodCount, 1, 0xfffffffe);
  validateCapacity(id, 'lag', lag, 1, periodCount);
  return new Uint32Array([lag]);
}
