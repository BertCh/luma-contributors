// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Bounds the dense matrix, class lookups and per-class marginal walks. */
export const GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT = 64;
/** Unweighted counts, marginals and the total remain exact as float32 integers. */
export const GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT = 2 ** 24;

/** At the row cap exact total mass is at most 2^56. Positive chance terms stay normal in float32. */
export const GPU_CLASSIFICATION_AGREEMENT_MINIMUM_POSITIVE_WEIGHT = 2 ** -32;
export const GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_WEIGHT = 2 ** 32;

/** Bit flags in each class's output.validity word. */
export const GPU_CLASSIFICATION_AGREEMENT_VALIDITY = Object.freeze({
  precision: 1,
  recall: 2,
  f1: 4,
  intersectionOverUnion: 8
});

/** Values in the one-row output.status.code view. */
export const GPU_CLASSIFICATION_AGREEMENT_STATUS = Object.freeze({
  success: 0,
  empty: 1,
  undefinedKappa: 2,
  nonFiniteWeightSum: 3
});

/** Maximum nodes for the published sort, including all radix scans at the row and key caps. */
export const CLASSIFICATION_AGREEMENT_SORT_NODE_ALLOWANCE = 128;
