// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const ANALYSIS_AWARE_CODEC_ID = 'analysis-aware-codec-selection';
export const GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH = 1;
/** Caps graph expansion and the single-invocation scan of candidate summaries. */
export const GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CANDIDATE_COUNT = 16;
/** Bounds each row-proportional scratch view to 32 MiB. */
export const GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_ROW_COUNT = 2 ** 23;
/** Bounds full decoded scratch and keeps all supported payload byte lengths within uint32. */
export const GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CELL_COUNT = 2 ** 23;
/** Published packed GPUReduction uses up to three 256-way levels, plus final publication. */
export const ANALYSIS_AWARE_CODEC_REDUCTION_NODE_ALLOWANCE = 4;
/** One BC4 encode, one focal statistics dispatch and one task completion write. */
export const ANALYSIS_AWARE_CODEC_COMPRESSED_FOCAL_NODE_COUNT = 3;
export const ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT = 4;

/** Packs the inclusive error tolerance. Classification additionally requires tolerance <= 1. */
export function getGPUAnalysisAwareCodecParameterValues({
  tolerance
}: {
  tolerance: number;
}): Float32Array {
  validateFiniteNumber(ANALYSIS_AWARE_CODEC_ID, 'tolerance', tolerance, 0);
  return Float32Array.of(tolerance);
}
