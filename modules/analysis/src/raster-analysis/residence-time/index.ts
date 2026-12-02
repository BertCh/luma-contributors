// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUResidenceTime} from './gpu-residence-time';
export type {
  GPUResidenceTimeOutput,
  GPUResidenceTimeProps,
  GPUResidenceTimeVelocitySlice
} from './gpu-residence-time';
export {
  getGPUResidenceTimeParameterValues,
  GPU_RESIDENCE_TIME_MAXIMUM_CELL_COUNT,
  GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION,
  GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS,
  GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
  GPU_RESIDENCE_TIME_NO_REGION,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from './residence-time-parameters';
export type {GPUResidenceTimeSettings} from './residence-time-parameters';
