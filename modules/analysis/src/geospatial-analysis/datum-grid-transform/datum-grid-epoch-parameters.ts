// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64ify} from '@luma.gl/shaders';
import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Packed scalar float32 words (high, residual) for one decimal-year target epoch. */
export function getGPUDatumGridEpochParameterValues(targetEpoch: number): Float32Array {
  validateFiniteNumber('datum-grid-transform', 'targetEpoch', targetEpoch);
  const words = new Float32Array(2);
  fp64ify(targetEpoch, words);
  return words;
}
