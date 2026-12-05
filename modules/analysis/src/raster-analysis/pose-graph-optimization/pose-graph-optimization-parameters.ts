// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POSE_GRAPH_OPTIMIZATION_ID = 'pose-graph-optimization';
/** Bounds the number of declared reachability rounds and node scratch. */
export const POSE_GRAPH_MAXIMUM_NODE_COUNT = 1024;
/** Bounds edge block scratch to under 5 MiB and the loss reduction to two hierarchical levels. */
export const POSE_GRAPH_MAXIMUM_EDGE_COUNT = 8192;
/** Bounds each CSR segment's gather work, including parallel edges. */
export const POSE_GRAPH_MAXIMUM_NODE_DEGREE = 64;
/** Outer and inner limits bound the number of GPU-gated dispatches declared per graph. */
export const POSE_GRAPH_MAXIMUM_ITERATIONS = 24;
export const POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS = 64;
/** Public pose ABI uses the shared row-major [R | t] record. */
export const POSE_GRAPH_WORDS_PER_POSE = GPU_POSE_RECORD_LAYOUT.wordCount;
export const POSE_GRAPH_INFORMATION_WORD_COUNT = 21;
export const POSE_GRAPH_PARAMETER_COUNT = 5;

export const POSE_GRAPH_TERMINATION = Object.freeze({
  ok: 0,
  notConverged: 1,
  diverged: 2,
  singular: 3,
  invalidInput: 4
} as const);

export type PoseGraphOptimizationShape = {
  nodeCount: number;
  edgeCount: number;
  maximumIterations?: number;
  maximumLinearIterations?: number;
};

export type PoseGraphOptimizationParameters = {
  loss?: 'quadratic' | 'huber' | 'cauchy';
  /** Radius in Mahalanobis units. */
  lossScale?: number;
  /** Zero selects Gauss–Newton. Positive values select adaptive Marquardt damping. */
  damping?: number;
  /** Absolute Euclidean norm of the anchored gradient in pose tangent coordinates. */
  gradientTolerance?: number;
  /** Relative Euclidean residual norm of the GPU linear solve. */
  linearTolerance?: number;
};

export const POSE_GRAPH_DEFAULT_ITERATIONS = 12;
export const POSE_GRAPH_DEFAULT_LINEAR_ITERATIONS = 32;
export const POSE_GRAPH_MINIMUM_DAMPING = Math.fround(1e-8);
export const POSE_GRAPH_MAXIMUM_DAMPING = 1e6;
export const POSE_GRAPH_MINIMUM_LOSS_SCALE = Math.fround(1e-6);
export const POSE_GRAPH_MAXIMUM_LOSS_SCALE = Math.fround(1e12);
export const POSE_GRAPH_MINIMUM_TOLERANCE = Math.fround(1e-8);

export function resolvePoseGraphOptimizationShape(id: string, shape: PoseGraphOptimizationShape) {
  const {
    nodeCount,
    edgeCount,
    maximumIterations = POSE_GRAPH_DEFAULT_ITERATIONS,
    maximumLinearIterations = POSE_GRAPH_DEFAULT_LINEAR_ITERATIONS
  } = shape;
  validateCapacity(id, 'nodeCount', nodeCount, 2, POSE_GRAPH_MAXIMUM_NODE_COUNT);
  validateCapacity(id, 'edgeCount', edgeCount, 1, POSE_GRAPH_MAXIMUM_EDGE_COUNT);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, POSE_GRAPH_MAXIMUM_ITERATIONS);
  validateCapacity(
    id,
    'maximumLinearIterations',
    maximumLinearIterations,
    1,
    POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS
  );
  return {nodeCount, edgeCount, maximumIterations, maximumLinearIterations};
}

/** Packs [loss code, loss scale, damping, gradient tolerance, linear tolerance]. */
export function getGPUPoseGraphOptimizationParameterValues({
  loss = 'quadratic',
  lossScale = 1,
  damping = 1e-3,
  gradientTolerance = 1e-5,
  linearTolerance = 1e-5
}: PoseGraphOptimizationParameters = {}): Float32Array {
  const id = POSE_GRAPH_OPTIMIZATION_ID;
  validateRequirement(
    id,
    loss === 'quadratic' || loss === 'huber' || loss === 'cauchy',
    'loss must be quadratic, huber or cauchy'
  );
  validateFiniteNumber(
    id,
    'lossScale',
    lossScale,
    POSE_GRAPH_MINIMUM_LOSS_SCALE,
    POSE_GRAPH_MAXIMUM_LOSS_SCALE
  );
  validateFiniteNumber(id, 'damping', damping, 0, POSE_GRAPH_MAXIMUM_DAMPING);
  validateRequirement(
    id,
    damping === 0 || Math.fround(damping) >= POSE_GRAPH_MINIMUM_DAMPING,
    'damping must be zero or at least 1e-8'
  );
  validateFiniteNumber(id, 'gradientTolerance', gradientTolerance, POSE_GRAPH_MINIMUM_TOLERANCE, 1);
  validateFiniteNumber(id, 'linearTolerance', linearTolerance, POSE_GRAPH_MINIMUM_TOLERANCE, 1);
  const lossCode = loss === 'quadratic' ? 0 : loss === 'huber' ? 1 : 2;
  return Float32Array.of(lossCode, lossScale, damping, gradientTolerance, linearTolerance);
}
