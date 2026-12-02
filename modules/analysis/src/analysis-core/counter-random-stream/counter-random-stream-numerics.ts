// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, getPhiloxUnitFloat, PHILOX_PURPOSES} from '../kernels/philox-random';
import {validateCapacity} from '../kernels/gpu-contributor-utils';
import {COUNTER_RANDOM_STREAM_ID} from './counter-random-stream-parameters';

export const COUNTER_RANDOM_DOMAIN = PHILOX_PURPOSES.counterRandomStream.id;
export const COUNTER_RANDOM_SCALE = 2 ** 24;
export const COUNTER_RANDOM_LOG_TWO = 11629080; // round(ln(2) * 2^24)
export const COUNTER_RANDOM_LOG_DEGREE = 22;
// Magnitudes of the coefficients of x^2 through x^12 in cos(pi*x/2), rounded to Q24.
export const COUNTER_RANDOM_COSINE_COEFFICIENTS = [
  20698061, 4255868, 350031, 15423, 423, 8
] as const;

/** All five address components are unsigned 32-bit integers. */
export type CounterRandomKey = {
  seed: number;
  scenario: number;
  cell: number;
  step: number;
  draw: number;
};

export type CounterRandomSample = {
  uint32: number;
  /** The high 24 bits of uint32, scaled to [0, 1). */
  uniform: number;
  /** Standard normal from the third and fourth Philox words. */
  normal: number;
  /** Unit-rate exponential from the second Philox word. */
  exponential: number;
};

function multiplyFixed(first: number, second: number): number {
  // Even radius * cosine fits within the exact integer range of binary64 (< 2^51).
  return Math.round((first * second) / COUNTER_RANDOM_SCALE);
}

function negativeLogFixed(word: number): number {
  const numerator = ((word >>> 9) << 1) | 1;
  const shift = Math.clz32(numerator) - 8;
  const delta = COUNTER_RANDOM_SCALE - (numerator << shift);
  // Normalize to m in [1/2, 1). Horner evaluation of -log(m) at delta = 1 - m.
  let tail = 0;
  for (let divisor = COUNTER_RANDOM_LOG_DEGREE; divisor >= 2; divisor--) {
    tail = Math.floor(COUNTER_RANDOM_SCALE / divisor) + multiplyFixed(delta, tail);
  }
  return shift * COUNTER_RANDOM_LOG_TWO + delta + multiplyFixed(delta, multiplyFixed(delta, tail));
}

function radiusFixed(negativeLog: number): number {
  // Restoring square root of (2 * negativeLog) << 24, with 15 input pairs then 12 zero pairs.
  // The 54-bit radicand is implicit. The root and remainder both fit in u32.
  const doubledLog = 2 * negativeLog;
  let root = 0;
  let remainder = 0;
  for (let pairIndex = 26; pairIndex >= 0; pairIndex--) {
    const pair = pairIndex >= 12 ? (doubledLog >>> (2 * (pairIndex - 12))) & 3 : 0;
    remainder = 4 * remainder + pair;
    const trial = 4 * root + 1;
    root *= 2;
    if (remainder >= trial) {
      remainder -= trial;
      root += 1;
    }
  }
  return root;
}

/** Rounds a nonnegative Q24 magnitude to float32. @internal */
export function getCounterRandomFloatFromFixed(magnitude: number): number {
  return Math.fround(magnitude / COUNTER_RANDOM_SCALE);
}

/** Box–Muller from Philox radius and angle words. @internal */
export function getCounterRandomNormalFromWords(radiusWord: number, angleWord: number): number {
  const phase = angleWord >>> 8;
  const quadrant = phase >>> 22;
  const quarterPhase = (phase & 0x3fffff) << 2;
  const angle = quadrant & 1 ? COUNTER_RANDOM_SCALE - quarterPhase : quarterPhase;
  const angleSquared = multiplyFixed(angle, angle);
  let polynomial = 0;
  for (let index = COUNTER_RANDOM_COSINE_COEFFICIENTS.length - 1; index >= 0; index--) {
    polynomial =
      COUNTER_RANDOM_COSINE_COEFFICIENTS[index] - multiplyFixed(angleSquared, polynomial);
  }
  // Clamp the tiny polynomial error at pi/2. Exact quadrant boundaries produce canonical +0.
  const cosine =
    angle === COUNTER_RANDOM_SCALE
      ? 0
      : Math.max(0, COUNTER_RANDOM_SCALE - multiplyFixed(angleSquared, polynomial));
  const magnitude = multiplyFixed(radiusFixed(negativeLogFixed(radiusWord)), cosine);
  const value = getCounterRandomFloatFromFixed(magnitude);
  return magnitude !== 0 && ((quadrant + 1) & 2) !== 0 ? -value : value;
}

/** Unit-rate exponential from one Philox word. @internal */
export function getCounterRandomExponentialFromWord(word: number): number {
  return getCounterRandomFloatFromFixed(negativeLogFixed(word));
}

/** CPU twin of the WGSL samplers. Each sample is addressed directly with no shared state. */
export function getCounterRandomSample(key: CounterRandomKey): CounterRandomSample {
  const {seed, scenario, cell, step, draw} = key;
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'scenario', scenario, 0, 0xffffffff);
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'cell', cell, 0, 0xffffffff);
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'step', step, 0, 0xffffffff);
  validateCapacity(COUNTER_RANDOM_STREAM_ID, 'draw', draw, 0, 0xffffffff);
  const [uint32, exponentialWord, radiusWord, angleWord] = getPhilox4x32(
    [cell, step, draw, COUNTER_RANDOM_DOMAIN],
    [seed, scenario]
  );
  return {
    uint32,
    uniform: getPhiloxUnitFloat(uint32),
    normal: getCounterRandomNormalFromWords(radiusWord, angleWord),
    exponential: getCounterRandomExponentialFromWord(exponentialWord)
  };
}
