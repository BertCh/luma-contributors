// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Bound on candidate scoring and on the number of candidates compared by each argmax lane. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT = 4096;
/** Bounds the per-target outputs and the packed-word reduction. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT = 2 ** 20;
/** Bounds the work per round and caps the packed masks at 16 MiB. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT = 2 ** 22;
/** Bounds replay graph size and the fixed/selected-site loops for each target. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT = 64;
/** Bounds the positive integer costs and their exact cross-products with accumulated weight. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_COST = 2 ** 24;
/** Smallest positive weight supported by the exact accumulator. */
export const GPU_VIEWSHED_COVERAGE_MINIMUM_POSITIVE_WEIGHT = 2 ** -100;
/** The sum of the largest legal weights over the largest grid remains finite in float32. */
export const GPU_VIEWSHED_COVERAGE_MAXIMUM_WEIGHT = 2 ** 100;

export const COVERAGE_WORD_BIT_COUNT = 32;
/** Eight 32-bit limbs cover the complete exact weighted sum. @internal */
export const COVERAGE_WEIGHT_LIMB_COUNT = 8;
/** Fits 256 exact partial weights or argmax entries in core WebGPU workgroup storage. @internal */
export const COVERAGE_SCORE_WORKGROUP_SIZE = 256;

/** Number of uint32 elements read from the optional placement parameter view. */
export const GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH = 1;

/** Writes the per-frame cost budget for the gain-per-cost mode. Costs use integer budget units. */
export function getGPUViewshedCoveragePlacementParameterValues(costBudget: number): Uint32Array {
  validateCapacity('GPUViewshedCoveragePlacement', 'costBudget', costBudget, 0);
  return new Uint32Array([costBudget]);
}
