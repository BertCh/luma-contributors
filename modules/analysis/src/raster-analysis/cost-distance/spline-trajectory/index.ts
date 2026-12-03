// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUSplineTrajectoryFit} from './gpu-spline-trajectory-fit';
export type {
  GPUSplineTrajectoryFitOutput,
  GPUSplineTrajectoryFitProps,
  GPUSplineTrajectoryFitStatus
} from './gpu-spline-trajectory-fit';
export {
  getGPUSplineTrajectoryFitParameterValues,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_CONTROL_COUNT,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_ITERATIONS,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_SAMPLES_PER_SPAN,
  GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH
} from './spline-trajectory-parameters';
export type {GPUSplineTrajectoryFitSettings} from './spline-trajectory-parameters';
