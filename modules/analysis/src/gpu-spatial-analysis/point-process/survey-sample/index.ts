// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUSpatialSampleLocalVariance} from './gpu-spatial-sample-local-variance';
export {getGPUSpatialSampleLocalVarianceParameterValues} from './gpu-spatial-sample-local-variance';
export type {
  GPUSpatialSampleLocalVarianceOutput,
  GPUSpatialSampleLocalVarianceProps
} from './gpu-spatial-sample-local-variance';
export type {GPUSpatialSampleReplacement} from '../gpu-spatial-balanced-sample';
export {GPUSpatialSampleLocalVarianceOperation} from './gpu-spatial-sample-local-variance-operation';
export type {SpatialSampleLocalVarianceOperationProps} from './gpu-spatial-sample-local-variance-operation';
export {
  CPUSpatialSampleLocalVarianceOperation,
  computeSpatialSampleLocalVarianceOnCPU
} from './cpu-spatial-sample-local-variance-operation';
export type {CPUSpatialSampleLocalVarianceResult} from './cpu-spatial-sample-local-variance-operation';
