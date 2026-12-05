// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CounterRandomKey} from '../../counter-random-stream/counter-random-stream-numerics';
import {validateCapacity, validateFiniteNumber} from '../../kernels/gpu-contributor-utils';

/** Softmax tree depth is at most 18. Also bounds the published radix sort's scratch. */
export const MAXIMUM_DECODE_VOCABULARY_SIZE = 2 ** 18;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
export const NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS = 8;

export type GPUNeuralTokenSamplingParameters = CounterRandomKey & {
  /** Zero disables the cap. Otherwise use at most this many logits, up to vocabularySize. */
  topK?: number;
  /** Positive normal float32 through one. Defaults to one (no nucleus truncation). */
  topP?: number;
  /** Positive normal, finite float32, defaults to one. */
  temperature?: number;
};

/** Packs the dynamic epsilon for GPUNeuralRMSNorm. */
export function getGPUNeuralRMSNormParameterValues(epsilon = 1e-5): Float32Array {
  validateFiniteNumber(
    'neural-rms-norm',
    'epsilon',
    epsilon,
    MINIMUM_NORMAL_FLOAT32,
    MAXIMUM_FLOAT32
  );
  return Float32Array.of(epsilon);
}

/** Packs [topK, topP bits, temperature bits, seed, scenario, cell, step, draw]. */
export function getGPUNeuralTokenSamplingParameterValues(
  parameters: GPUNeuralTokenSamplingParameters
): Uint32Array {
  const id = 'neural-token-sampling';
  const {topK = 0, topP = 1, temperature = 1, seed, scenario, cell, step, draw} = parameters;
  validateCapacity(id, 'topK', topK, 0, MAXIMUM_DECODE_VOCABULARY_SIZE);
  validateFiniteNumber(id, 'topP', topP, MINIMUM_NORMAL_FLOAT32, 1);
  validateFiniteNumber(id, 'temperature', temperature, MINIMUM_NORMAL_FLOAT32, MAXIMUM_FLOAT32);
  for (const [name, word] of Object.entries({seed, scenario, cell, step, draw})) {
    validateCapacity(id, name, word, 0, 0xffffffff);
  }
  const result = Uint32Array.of(topK, 0, 0, seed, scenario, cell, step, draw);
  new Float32Array(result.buffer).set([topP, temperature], 1);
  return result;
}
