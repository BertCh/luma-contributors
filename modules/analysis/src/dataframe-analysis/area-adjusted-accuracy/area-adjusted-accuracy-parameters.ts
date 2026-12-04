// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Bounds the per-estimate stratum walk and the number of input matrix dispatches. */
export const GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT = 64;

/**
 * Area bounds in caller units. Together with the 64-stratum and exact sample count caps,
 * they keep nonzero area-weighted cells and standard errors in the normal float32 range.
 */
export const GPU_AREA_ADJUSTED_ACCURACY_MINIMUM_POSITIVE_AREA = 2 ** -16;
export const GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_AREA = 2 ** 64;

/** Bit flags in the one-row output.validity view. */
export const GPU_AREA_ADJUSTED_ACCURACY_VALIDITY = Object.freeze({
  pointEstimates: 1,
  uncertainty: 2
});

/** Two input-evidence words, three checked state words, and four global state words. */
export const AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT = 2;
export const AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT = 3;
export const AREA_ACCURACY_SURVEY_STATE_COMPONENT_COUNT = 4;

/** One lane per reference row or estimate, plus one lane for the diagonal estimand. */
export const AREA_ACCURACY_WORKGROUP_SIZE = 32;
/** In addition to one ingestion dispatch per stratum. */
export const AREA_ACCURACY_FIXED_NODE_COUNT = 5;
/** The moment publication dispatch uses four input and three output bindings. */
export const AREA_ACCURACY_MAXIMUM_KERNEL_BINDING_COUNT = 7;
