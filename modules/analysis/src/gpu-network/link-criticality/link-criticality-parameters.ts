// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LINK_CRITICALITY_ID = 'link-closure-criticality';
export const LINK_CRITICALITY_OPERATION = 'GPULinkClosureCriticality';

/** Limits the number of distinct caller-owned batch ports. The ensemble also caps command work. */
export const MAXIMUM_LINK_CLOSURE_CANDIDATES = 128;
/** Bounds the CSR, lane-expanded routing state and OD reduction scratch. */
export const MAXIMUM_LINK_CLOSURE_ROWS = 2 ** 20;
/** Bounds a simple path with at most MAXIMUM_LINK_CLOSURE_ROWS edges by 2^100. */
export const MAXIMUM_LINK_CLOSURE_EDGE_COST = 2 ** 80;
/** Leaves headroom for a signed sum over MAXIMUM_LINK_CLOSURE_ROWS pairs. */
export const MAXIMUM_LINK_CLOSURE_PAIR_VALUE = 2 ** 100;

export const DEFAULT_LINK_CLOSURE_ITERATIONS = 64;
export const LINK_CLOSURE_REDUCTION_BLOCK_SIZE = 256;

/**
 * For one lane-expanded matrix batch with target gather and convergence: maximumIterations + 8.
 * Five glue kernels, eight fixed-tree segmented reductions and at most four commands for the
 * published integer reduction of up to MAXIMUM_LINK_CLOSURE_ROWS + 1 edge/selection flags.
 */
export const LINK_CLOSURE_MODEL_FIXED_NODE_ALLOWANCE = 25;

export type LinkClosureModelPlan = {
  readonly id: string;
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly originCount: number;
  readonly maximumIterations: number;
  readonly localIterations?: number;
};
