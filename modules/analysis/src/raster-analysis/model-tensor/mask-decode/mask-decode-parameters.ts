// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const MASK_DECODER_ID = 'model-mask-decoder';
/** Missing class index, also used as NoData on the decoded label band. */
export const GPU_MODEL_MASK_UNKNOWN_LABEL = 0xffffffff;

export type GPUModelMaskDecoderParameterOptions = {
  /** Minimum winning probability to emit a label, inclusive. Defaults to zero. */
  confidenceThreshold?: number;
};

/** Packs one float32 for the caller's replayable GPUParameterBuffer. */
export function getGPUModelMaskDecoderParameterValues({
  confidenceThreshold = 0
}: GPUModelMaskDecoderParameterOptions = {}): Float32Array {
  validateFiniteNumber(MASK_DECODER_ID, 'confidenceThreshold', confidenceThreshold, 0, 1);
  return new Float32Array([confidenceThreshold]);
}
