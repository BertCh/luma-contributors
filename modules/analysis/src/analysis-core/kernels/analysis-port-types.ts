// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUConvolutionProps,
  GPUFiniteDifference3DProps,
  GPUGroupAggregation,
  GPUReductionProps,
  GPUSegmentedReductionProps
} from '@luma.gl/graph/gpu-primitives';
import type {GPUGridBinningProps} from '@luma.gl/graph/gpu-geospatial';
import type {GPUVisibilityWorkflowProps} from '@luma.gl/graph/gpu-scene';

export type AnalysisGridBinningBounds = GPUGridBinningProps['bounds'];
export type AnalysisGroupAggregationOperation = GPUGroupAggregation['operation'];
export type AnalysisVisibilityPredicate = GPUVisibilityWorkflowProps['predicates'][number];
export type AnalysisConvolutionStrategy = NonNullable<GPUConvolutionProps['strategy']>;
export type AnalysisFiniteDifference3DPlanProps = Omit<
  GPUFiniteDifference3DProps,
  'id' | 'input' | 'output'
>;
export type AnalysisReductionOperation = GPUReductionProps['operation'];
export type AnalysisSegmentedReductionOperation = GPUSegmentedReductionProps['operation'];
