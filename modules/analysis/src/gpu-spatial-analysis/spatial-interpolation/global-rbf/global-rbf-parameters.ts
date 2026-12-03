// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const GPU_GLOBAL_RBF_PARAMETER_LENGTH = 2;
/** Smallest positive normal float32 shape parameter (portable to devices that flush subnormals). */
export const GPU_GLOBAL_RBF_MINIMUM_EPSILON = 2 ** -126;
/** Zero requests interpolation. Positive smoothing adds a diagonal regularizer. */
export const GPU_GLOBAL_RBF_MINIMUM_SMOOTHING = 0;

export type GPUGlobalRBFParameters = {
  /** Multiplier of native planar separation. Default 1. */
  epsilon?: number;
  /** Nonnegative diagonal regularizer for every usable sample. Default 0. */
  smoothing?: number;
};

/** Packs `[epsilon, smoothing]` for a float32 `GPUParameterBuffer`. */
export function getGPUGlobalRBFParameterValues(
  options: GPUGlobalRBFParameters = {},
  id: string = 'global-rbf'
): Float32Array {
  const epsilon = options.epsilon ?? 1;
  const smoothing = options.smoothing ?? 0;
  validateFiniteNumber(id, 'epsilon', epsilon, GPU_GLOBAL_RBF_MINIMUM_EPSILON);
  validateFiniteNumber(id, 'smoothing', smoothing, GPU_GLOBAL_RBF_MINIMUM_SMOOTHING);
  return new Float32Array([epsilon, smoothing]);
}
