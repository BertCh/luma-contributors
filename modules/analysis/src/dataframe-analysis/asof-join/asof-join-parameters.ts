// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const AS_OF_JOIN_ID = 'as-of-join';

/** Two words per time plus up to 63 leading words in an aligned binding must fit uint32 indexing. */
export const AS_OF_JOIN_MAXIMUM_ROW_COUNT = 0x7fffffe0;

const MAXIMUM_WORD_TOLERANCE = (1n << 64n) - 1n;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/**
 * Encodes the inclusive tolerance, in timestamp ticks, for a caller-owned GPUParameterBuffer.
 * Pass a number for float32 timestamps (one float32) or a bigint for signed time words
 * (two uint32 words, low first, representing an unsigned duration).
 */
export function getGPUAsOfJoinParameterValues(tolerance: number): Float32Array;
export function getGPUAsOfJoinParameterValues(tolerance: bigint): Uint32Array;
export function getGPUAsOfJoinParameterValues(
  tolerance: number | bigint
): Float32Array | Uint32Array;
export function getGPUAsOfJoinParameterValues(
  tolerance: number | bigint
): Float32Array | Uint32Array {
  if (typeof tolerance === 'bigint') {
    validateRequirement(
      AS_OF_JOIN_ID,
      tolerance >= 0n && tolerance <= MAXIMUM_WORD_TOLERANCE,
      `tolerance must be an unsigned duration in [0, ${MAXIMUM_WORD_TOLERANCE}]; received ${tolerance}`
    );
    return new Uint32Array([Number(tolerance & 0xffffffffn), Number(tolerance >> 32n)]);
  }
  validateFiniteNumber(AS_OF_JOIN_ID, 'tolerance', tolerance, 0, MAXIMUM_FLOAT32);
  validateRequirement(
    AS_OF_JOIN_ID,
    tolerance >= 0,
    'tolerance must be non-negative before rounding to float32'
  );
  return new Float32Array([Math.fround(tolerance)]);
}
