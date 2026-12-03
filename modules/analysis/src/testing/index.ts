// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Private test utilities shared by this workspace's analysis and lenses tests. Resolved through
 * the `paths` alias in tsconfig.json; not a published export of `@luma-contributors/analysis`.
 * Import only from test code: it depends on `vitest` and `wgsl_reflect`.
 */
export {
  CORE_PRIVATE_MEMORY_LIMIT_BYTES,
  CORE_WORKGROUP_STORAGE_LIMIT_BYTES,
  countDistinctPipelines,
  createInputBuffer,
  createNullWebGPUDevice,
  createOutputBuffer,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getGPUCommandNodePipelineKeys,
  getGPUCommandNodeShaderModuleKeys,
  getParsedKernelSources,
  getPrivateMemoryBytes,
  getStorageBindingCount,
  getWorkgroupMemoryBytes,
  isSoftwareDevice,
  readCompactIds,
  readFloat32,
  readUint32,
  recordComputePipelines,
  sortNumbers,
  submitGraph
} from './gpu-contributor-test-utils';
export type {
  PipelineKeyOptions,
  RecordedGPUKernelSource,
  RecordedPipeline
} from './gpu-contributor-test-utils';
export {expectNumericArrayClose} from './expect-numeric-array-close';
export type {NumericArrayTolerance} from './expect-numeric-array-close';
export {requireTestDevice} from './require-test-device';

// Internals that dependent packages' tests exercise directly.
export {importGraphBuffer} from '../analysis-core/kernels/gpu-contributor-utils';
export {
  getGPUResourceCounts,
  getGPUResourceLeaks,
  validateNoGPUResourceLeaks
} from './gpu-resource-counts';
export type {GPUResourceCounts} from './gpu-resource-counts';
export {
  AdjointDotProductCheck,
  FiniteDifferenceGradientCheck,
  INVERSE_PROBLEM_MAXIMUM_GRADIENT_PARAMETER_COUNT,
  INVERSE_PROBLEM_MAXIMUM_GRADIENT_STEP_SIZE_COUNT,
  INVERSE_PROBLEM_MAXIMUM_VECTOR_LENGTH,
  TwinExperiment
} from './inverse-problem/index';
export type {
  AdjointDotProductCheckProps,
  AdjointDotProductCheckResult,
  FiniteDifferenceGradientCheckProps,
  FiniteDifferenceGradientCheckResult,
  FiniteDifferenceGradientCheckStep,
  InverseProblemObservationNoise,
  InverseProblemVectorOperator,
  TwinExperimentProps,
  TwinExperimentResult
} from './inverse-problem/index';
