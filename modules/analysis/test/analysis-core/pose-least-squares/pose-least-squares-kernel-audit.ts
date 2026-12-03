// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUPoseLeastSquares,
  type GPUPoseLeastSquaresProps
} from '../../../src/analysis-core/kernels/pose-least-squares/gpu-pose-least-squares';
import {
  POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT,
  POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS
} from '../../../src/analysis-core/kernels/pose-least-squares/pose-least-squares-parameters';
import type {KernelAuditCase, KernelAuditContext} from '../kernel-audit/kernel-audit-context';

export function createPoseLeastSquaresAuditProps(
  context: KernelAuditContext,
  batchCount: number,
  observationCount: number
): GPUPoseLeastSquaresProps {
  const rowCount = batchCount * observationCount;
  return {
    batchCount,
    observationCount,
    cameraPositions: context.view('float32x3', rowCount),
    observations: context.view('float32x2', rowCount),
    mask: context.view('uint32', rowCount),
    damping: context.view('float32', batchCount),
    parameters: context.view('float32', 4),
    output: {
      step: context.view('float32', batchCount * 6),
      diagnostics: context.view('float32x4', batchCount),
      flags: context.view('uint32', batchCount)
    }
  };
}

export const POSE_LEAST_SQUARES_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    entry: 'analysis-core',
    exportName: 'GPUPoseLeastSquares',
    name: 'maximum batch and observation sizes with eight bindings',
    build: context =>
      context.graph.add(new GPUPoseLeastSquares(createPoseLeastSquaresAuditProps(
        context,
        POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT,
        POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS
      )))
  },
  {
    entry: 'analysis-core',
    exportName: 'GPUPoseLeastSquares',
    name: 'batchCount-above-maximum',
    build: context =>
      context.construct(GPUPoseLeastSquares, {
        ...createPoseLeastSquaresAuditProps(context, 1, 8),
        batchCount: POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT + 1
      })
  },
  {
    entry: 'analysis-core',
    exportName: 'GPUPoseLeastSquares',
    name: 'observationCount-above-maximum',
    build: context =>
      context.construct(GPUPoseLeastSquares, {
        ...createPoseLeastSquaresAuditProps(context, 1, 8),
        observationCount: POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS + 1
      })
  }
];
