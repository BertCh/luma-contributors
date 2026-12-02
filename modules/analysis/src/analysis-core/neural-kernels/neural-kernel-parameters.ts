// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateFiniteNumber} from '../kernels/gpu-contributor-utils';

/** Packs [scale bits (zero selects the default), query position offset, key position offset]. */
export function getGPUNeuralAttentionParameterValues(
  scale?: number,
  queryPositionOffset = 0,
  keyPositionOffset = 0
): Uint32Array {
  const id = 'neural-flash-attention';
  if (scale !== undefined) validateFiniteNumber(id, 'scale', scale, 2 ** -126);
  validateCapacity(id, 'queryPositionOffset', queryPositionOffset, 0, 0xffffffff);
  validateCapacity(id, 'keyPositionOffset', keyPositionOffset, 0, 0xffffffff);
  const words = Uint32Array.of(0, queryPositionOffset, keyPositionOffset);
  new Float32Array(words.buffer)[0] = scale ?? 0;
  return words;
}

/** Packs one replayable unsigned position offset for standalone rotary embedding. */
export function getGPUNeuralRotaryParameterValues(positionOffset = 0): Uint32Array {
  validateCapacity('neural-rotary-embedding', 'positionOffset', positionOffset, 0, 0xffffffff);
  return Uint32Array.of(positionOffset);
}

/** Packs the replayable positive epsilon added to the population variance. */
export function getGPUNeuralLayerNormParameterValues(epsilon = 1e-5): Float32Array {
  validateFiniteNumber('neural-residual-layer-norm', 'epsilon', epsilon, 2 ** -126);
  return new Float32Array([epsilon]);
}
