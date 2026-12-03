// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const BAYESIAN_CHANGE_ID = 'bayesian-change-accumulation';

/** One log2 evidence unit is represented by 2^16 integer units. */
export const BAYESIAN_CHANGE_LOG_SCALE = 65_536;
/** One counter for zero likelihoods per class, wide enough for every epoch in a series. */
export const BAYESIAN_CHANGE_ZERO_COUNT_BITS = 9;
/**
 * Caps accumulated log evidence at 256 × 149 × 2^16 = 2,499,805,184, below uint32
 * overflow even for the smallest positive float32 likelihood in every epoch.
 */
export const MAXIMUM_BAYESIAN_CHANGE_EPOCH_COUNT = 256;
/** Keeps the largest packed destination at 16 MiB and the scans within three levels. */
export const MAXIMUM_BAYESIAN_CHANGE_ROW_COUNT = 1_048_576;
