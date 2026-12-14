// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Exact Int64 time on a GPU that only has 32-bit numbers.
 *
 * A time is an absolute signed 64-bit integer, typically Arrow `Int64` or `Timestamp` epoch
 * milliseconds, stored as its two little-endian `uint32` words `(low, high)`: one `uint32x2` row,
 * which for an Arrow leaf is the leaf's own bytes ({@link getInt64TimeWords}). Per-frame instants
 * such as a playhead or a window edge use the same words plus an f32 fraction in `[0, 1)` for
 * sub-unit motion ({@link splitTimeWords}). Kernels subtract two times with a borrow, which is exact,
 * and only then convert the difference to f32 ({@link TIME_WORDS_WGSL}). There is no epoch to
 * choose and nothing to rebase when the playhead moves days or years.
 *
 * Precision: comparisons are exact for every Int64 value, including the extremes (an
 * `INT64_MIN`/`INT64_MAX` "unbounded" window): they order the words lexicographically, never by
 * the sign of a wrapped difference. A converted difference is exact below 2^24 units and rounded to
 * f32 above (relative error below 2^-23, two roundings), with the correct sign for any two values.
 */

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {packTimeWindowFadeDuration} from './time-window-parameters';

/**
 * Int64 word timestamps: one packed `uint32x2` row `(low, high)` per row, a single view or an
 * ordered vector of chunks, for example an Arrow `Int64` or `Timestamp` column uploaded as is.
 */
export type GPUInt64TimeWordRows = GraphDataView<'uint32x2'> | GraphVectorView<'uint32x2'>;

/** Number of uint32 elements in a word time-window parameter buffer. */
export const GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH = 8;

const INT64_MINIMUM = -(2n ** 63n);
const INT64_MAXIMUM = 2n ** 63n - 1n;
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

/** One instant split into Int64 words and an f32 fraction, `value = high * 2^32 + low + fraction`. */
export type GPUTimeWords = {
  /** Low word of the integer part, as an unsigned 32-bit value. */
  low: number;
  /** High word of the integer part in two's complement, as an unsigned 32-bit value. */
  high: number;
  /** f32 fraction in `[0, 1)`. Always 0 for a `bigint` instant. */
  fraction: number;
};

/**
 * CPU description of one per-frame time window over Int64 word timestamps, the word-mode settings of {@link GPUTimeWindowFilter}.
 *
 * Instants use the unit of the timestamps, for example epoch milliseconds. A `number` may carry a
 * fraction (a smooth playhead); a `bigint` is an exact integer.
 */
export type GPUTimeWindowFilterWordSettings = {
  /** Inclusive window start. */
  start: number | bigint;
  /** Inclusive window end. A window with `end < start` accepts nothing. */
  end: number | bigint;
  /** Ramp from 0 to 1 after `start`. Zero disables it, and a positive duration must pack to at least 2^-126. */
  startFadeDuration?: number;
  /** Ramp from 1 to 0 before `end`. Zero disables it, and a positive duration must pack to at least 2^-126. */
  endFadeDuration?: number;
};

/**
 * Splits one instant into Int64 words and an f32 fraction.
 *
 * A `number` is split into `floor(value)` and `Math.fround(value - floor(value))`; when the fraction
 * rounds up to 1 the integer part is incremented instead, so the fraction stays in `[0, 1)`.
 *
 * @throws If a `number` is not finite or its integer part is not a safe integer, or a `bigint` is
 * outside the signed 64-bit range.
 */
export function splitTimeWords(value: number | bigint): GPUTimeWords {
  let integer: bigint;
  let fraction = 0;
  if (typeof value === 'bigint') {
    integer = value;
  } else {
    if (!Number.isFinite(value)) {
      throw new Error('Time words require a finite instant');
    }
    let whole = Math.floor(value);
    fraction = Math.fround(value - whole);
    if (fraction >= 1) {
      whole += 1;
      fraction = 0;
    }
    if (!Number.isSafeInteger(whole)) {
      throw new Error('Time words require an instant whose integer part is a safe integer');
    }
    integer = BigInt(whole);
  }
  if (integer < INT64_MINIMUM || integer > INT64_MAXIMUM) {
    throw new Error('Time words require an instant inside the signed 64-bit range');
  }
  const unsigned = BigInt.asUintN(64, integer);
  return {
    low: Number(unsigned & 0xffffffffn),
    high: Number(unsigned >> 32n),
    fraction
  };
}

/** Joins Int64 words back into a `bigint`, the inverse of the integer part of {@link splitTimeWords}. */
export function joinTimeWords(low: number, high: number): bigint {
  return BigInt.asIntN(64, (BigInt(high >>> 0) << 32n) | BigInt(low >>> 0));
}

/**
 * Returns the `(low, high)` words of Int64 values as a zero-copy `Uint32Array` over the same bytes,
 * two words per row, ready to upload as a `uint32x2` column.
 *
 * @throws On a big-endian platform, where the in-memory words would be swapped.
 */
export function getInt64TimeWords(values: BigInt64Array | BigUint64Array): Uint32Array {
  if (!IS_LITTLE_ENDIAN) {
    throw new Error('Int64 time words require a little-endian platform');
  }
  return new Uint32Array(values.buffer, values.byteOffset, values.length * 2);
}

/**
 * Packs a word time window into the 8-element `uint32` layout read by word-time kernels.
 *
 * Layout: `[startLow, startHigh, endLow, endHigh, startFraction, endFraction, startFadeDuration,
 * endFadeDuration]`, where the last four are f32 bit patterns. Write it into a
 * `GPUParameterBuffer` with `format: 'uint32'` between encodings.
 *
 * @param settings Time window to encode.
 * @param target Optional destination of at least 8 elements. A new array is returned when omitted.
 * @throws If an instant cannot be split exactly into integer words and a float32 fraction, a fade is
 * negative, non-finite or below the positive normal float32 minimum after packing, or `target`
 * is too short.
 * Exactly representable equal endpoints and reversed windows remain legal. Validation leaves `target` unchanged.
 */
export function getGPUTimeWindowFilterWordParameterValues(
  settings: GPUTimeWindowFilterWordSettings,
  target: Uint32Array = new Uint32Array(GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH)
): Uint32Array {
  const {start: startValue, end: endValue, startFadeDuration, endFadeDuration} = settings;
  const start = packWordTimeEndpoint('start', startValue);
  const end = packWordTimeEndpoint('end', endValue);
  const startFade = packTimeWindowFadeDuration('startFadeDuration', startFadeDuration);
  const endFade = packTimeWindowFadeDuration('endFadeDuration', endFadeDuration);
  const packed = new Uint32Array(GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH);
  packed.set([start.low, start.high, end.low, end.high]);
  new Float32Array(packed.buffer, 4 * Uint32Array.BYTES_PER_ELEMENT, 4).set([
    start.fraction,
    end.fraction,
    startFade,
    endFade
  ]);
  // A settings getter can resize a caller-owned buffer before the write.
  validateRequirement(
    'time-window-filter',
    target.length >= GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH,
    `target must hold ${GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH} uint32 elements or more`
  );
  target.set(packed);
  return target;
}

function packWordTimeEndpoint(name: 'start' | 'end', value: number | bigint): GPUTimeWords {
  if (typeof value === 'bigint') {
    validateRequirement(
      'time-window-filter',
      value >= INT64_MINIMUM && value <= INT64_MAXIMUM,
      `${name} must be in the signed 64-bit range`
    );
    return splitTimeWords(value);
  }
  validateRequirement('time-window-filter', Number.isFinite(value), `${name} must be finite`);
  const whole = Math.floor(value);
  validateRequirement(
    'time-window-filter',
    Number.isSafeInteger(whole),
    `${name} must have a safe integer part when supplied as a number`
  );
  const words = splitTimeWords(value);
  // Splitting a fraction that rounds up to 1 carries into the integer lane. Reject that carry
  // and any other rounding loss, so comparing the two encoded instants preserves their order.
  validateRequirement(
    'time-window-filter',
    joinTimeWords(words.low, words.high) === BigInt(whole) &&
      words.fraction === value - whole &&
      whole + words.fraction === value,
    `${name} must have an exactly representable float32 fraction`
  );
  return words;
}

/**
 * WGSL helpers for Int64 word times stored as `vec2<u32>(low, high)`.
 *
 * - `timeWordsSubtract(a, b)`: exact two's-complement `a - b` with a borrow, modulo 2^64.
 * - `timeWordsIsNegative(d)`: sign bit of a wrapped difference. It is the sign of `a - b` only
 *   when `|a - b| < 2^63`; order times with `timeWordsCompare` instead.
 * - `timeWordsToF32(d)`: wrapped signed difference rounded to f32 (exact below 2^24), with the
 *   same `|a - b| < 2^63` caveat; `timeWordsDifferenceToF32` has none.
 * - `timeWordsCompare(a, b)`: exact signed order of two Int64 values, -1, 0 or 1.
 * - `timeWordsDifferenceToF32(a, b)`: `a - b` rounded to f32 with the right sign for every pair.
 * - `isTimeWordsAtLeast(a, aFraction, b, bFraction)`: exact `a + aFraction >= b + bFraction` for
 *   fractions in `[0, 1)`. The fractions only matter when the integer parts are equal.
 * - `timeWordsDifference(a, aFraction, b, bFraction)`: `(a + aFraction) - (b + bFraction)` in f32.
 */
export const TIME_WORDS_WGSL = /* wgsl */ `
fn timeWordsSubtract(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let borrow = select(0u, 1u, a.x < b.x);
  return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}

fn timeWordsIsNegative(difference: vec2<u32>) -> bool {
  return (difference.y & 0x80000000u) != 0u;
}

fn timeWordsToF32(difference: vec2<u32>) -> f32 {
  let negative = timeWordsIsNegative(difference);
  var low = difference.x;
  var high = difference.y;
  if (negative) {
    low = ~difference.x + 1u;
    high = ~difference.y + select(0u, 1u, low == 0u);
  }
  let magnitude = f32(high) * 4294967296.0 + f32(low);
  return select(magnitude, -magnitude, negative);
}

// Signed order: high words with the sign bit flipped compare as unsigned, then the low words.
fn timeWordsCompare(a: vec2<u32>, b: vec2<u32>) -> i32 {
  let aHigh = a.y ^ 0x80000000u;
  let bHigh = b.y ^ 0x80000000u;
  if (aHigh != bHigh) {
    return select(-1i, 1i, aHigh > bHigh);
  }
  if (a.x != b.x) {
    return select(-1i, 1i, a.x > b.x);
  }
  return 0i;
}

// The magnitude |a - b| is below 2^64, so subtracting the smaller from the larger is exact as an
// unsigned 64-bit value even when the signed difference overflows Int64.
fn timeWordsDifferenceToF32(a: vec2<u32>, b: vec2<u32>) -> f32 {
  let isForward = timeWordsCompare(a, b) >= 0i;
  let magnitudeWords = select(timeWordsSubtract(b, a), timeWordsSubtract(a, b), isForward);
  let magnitude = f32(magnitudeWords.y) * 4294967296.0 + f32(magnitudeWords.x);
  return select(-magnitude, magnitude, isForward);
}

fn isTimeWordsAtLeast(a: vec2<u32>, aFraction: f32, b: vec2<u32>, bFraction: f32) -> bool {
  let order = timeWordsCompare(a, b);
  if (order == 0i) {
    // Fractions are in [0, 1). Compare their encodings so a subnormal never compares as zero.
    return (bitcast<u32>(aFraction) & 0x7fffffffu) >= (bitcast<u32>(bFraction) & 0x7fffffffu);
  }
  return order > 0i;
}

fn timeWordsDifference(a: vec2<u32>, aFraction: f32, b: vec2<u32>, bFraction: f32) -> f32 {
  return timeWordsDifferenceToF32(a, b) + (aFraction - bFraction);
}
`;
