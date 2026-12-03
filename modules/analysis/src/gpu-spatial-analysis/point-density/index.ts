// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  GPU_POINT_DENSITY_MAXIMUM_FIXED_POINT_CELL_COUNT,
  GPUPointDensity
} from './gpu-point-density';
export type {
  GPUPointDensityBinning,
  GPUPointDensityHexagonAssignment,
  GPUPointDensityBounds,
  GPUPointDensityOutput,
  GPUPointDensityProps,
  GPUPointDensitySmoothing,
  GPUPointDensityStatistic,
  GPUPointDensitySumAccumulation
} from './gpu-point-density';
export {
  getGPUPointDensityHexagonCell,
  getGPUPointDensityHexagonCenter,
  getGPUPointDensityHexagonGridSize,
  GPU_POINT_DENSITY_HEXAGON_WGSL
} from './point-density-hexagon';
export {
  getGPUPointDensityD3HexagonCell,
  GPU_POINT_DENSITY_D3_HEXAGON_WGSL
} from './point-density-d3-hexagon';
export {
  createGPUPointDensityGaussianKernel,
  createGPUPointDensityGaussianKernel1D
} from './point-density-smoothing';
export {
  GPUProgressiveDensity,
  getGPUProgressiveDensityBatchParameterValues
} from './progressive-density/index';
export type {
  GPUProgressiveDensityBatchParameters,
  GPUProgressiveDensityOutput,
  GPUProgressiveDensityProps,
  GPUProgressiveDensityState,
  GPUProgressiveDensityStatus
} from './progressive-density/index';
export {
  getGPUKernelDensityParameterValues,
  GPU_KERNEL_DENSITY_PARAMETER_LENGTH,
  GPUKernelDensity
} from './gpu-kernel-density';
export type {
  GPUKernelDensityEdgeCorrection,
  GPUKernelDensityNormalization,
  GPUKernelDensityOutput,
  GPUKernelDensityProps,
  GPUKernelDensitySettings
} from './gpu-kernel-density';
export {
  evaluateGPUKernelDensityKernel,
  getGPUKernelDensitySupportRadius,
  getGPUKernelDensityBinnedErrorBound,
  getGPUKernelDensityWindowOverlap,
  GPU_KERNEL_DENSITY_AUTO_SUPPORT_CELLS,
  GPU_KERNEL_DENSITY_BINNED_MARGIN_BANDWIDTHS,
  GPU_KERNEL_DENSITY_BINNED_MINIMUM_BANDWIDTH_CELLS,
  GPU_KERNEL_DENSITY_GAUSSIAN_TRUNCATION
} from './kernel-density-math';
export type {
  GPUKernelDensityBandwidthRule,
  GPUKernelDensityKernel,
  GPUKernelDensityKernelName,
  GPUKernelDensityMethod,
  GPUKernelDensityWindow
} from './kernel-density-math';
export {GPUSpaceTimeKernelDensity} from './gpu-space-time-kernel-density';
export type {
  GPUSpaceTimeKernelDensityEdgeCorrection,
  GPUSpaceTimeKernelDensityOutput,
  GPUSpaceTimeKernelDensityProps
} from './gpu-space-time-kernel-density';
export {GPUSpaceTimeRelativeRisk} from './gpu-space-time-relative-risk';
export type {
  GPUSpaceTimeRelativeRiskOutput,
  GPUSpaceTimeRelativeRiskProps
} from './gpu-space-time-relative-risk';
export {
  evaluateGPUSpaceTimeTemporalKernel,
  getGPUSpaceTimeKernelDensityParameterValues,
  getGPUSpaceTimeTemporalSupportRadius,
  getGPUSpaceTimeTemporalWindowOverlap,
  GPU_SPACE_TIME_KERNEL_DENSITY_PARAMETER_LENGTH
} from './space-time-kernel-density-math';
export type {
  GPUSpaceTimeKernelDensitySettings,
  GPUSpaceTimeTemporalKernel,
  GPUSpaceTimeTemporalKernelName
} from './space-time-kernel-density-math';
export {
  getGPUAdaptiveBandwidthKernelDensityParameterValues,
  GPUAdaptiveBandwidthKernelDensity,
  GPU_ADAPTIVE_BANDWIDTH_DEFAULT_FACTOR_LIMIT,
  GPU_ADAPTIVE_BANDWIDTH_DEFAULT_SENSITIVITY,
  GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH,
  GPU_ADAPTIVE_BANDWIDTH_MAXIMUM_FACTOR_LIMIT
} from './gpu-adaptive-bandwidth-kernel-density';
export type {
  GPUAdaptiveBandwidthKernelDensityOutput,
  GPUAdaptiveBandwidthKernelDensityProps,
  GPUAdaptiveBandwidthKernelDensitySettings
} from './gpu-adaptive-bandwidth-kernel-density';

export {GPU_POINT_DENSITY_MAXIMUM_POINT_COUNT} from './gpu-point-density';

export {GPU_KERNEL_DENSITY_MAXIMUM_POINT_COUNT} from './gpu-kernel-density';

export type {GPUKernelDensityBandwidthPopulation} from './kernel-density-bandwidth';

export type {GPUDensityDeviceLimits, GPUDensityExecutionPlan} from './density-execution-plan';
export type {GPUPointDensityExecutionShape} from './gpu-point-density';
export type {GPUKernelDensityExecutionShape} from './gpu-kernel-density';
