// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../kernels/gpu-contributor-utils';

export const COUNTER_RANDOM_STREAM_ID = 'counter-random-stream';

/** A packed uint32x4 key view fits in the default 128 MiB WebGPU storage binding. */
export const MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT = 2 ** 23;

/** The published graph's bounded dispatch requires a power of two greater than one. */
export const MINIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE = 2;

/** Portable WebGPU limit on invocations in a one-dimensional workgroup. */
export const MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE = 256;

/** One uint32 seed for a caller-owned GPUParameterBuffer. */
export function getGPUCounterRandomStreamParameterValues(seed: number): Uint32Array {
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'seed', seed, 0, 0xffffffff);
  return new Uint32Array([seed]);
}
