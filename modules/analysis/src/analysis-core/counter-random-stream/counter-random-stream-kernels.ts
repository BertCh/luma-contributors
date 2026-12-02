// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_WGSL} from '../kernels/philox-random';
import {
  COUNTER_RANDOM_COSINE_COEFFICIENTS,
  COUNTER_RANDOM_DOMAIN,
  COUNTER_RANDOM_LOG_DEGREE,
  COUNTER_RANDOM_LOG_TWO,
  COUNTER_RANDOM_SCALE
} from './counter-random-stream-numerics';

/**
 * Self-contained WGSL module with CounterRandomKey(seed, scenario, cell, step, draw) and
 * counterRandomUint32, counterRandomUniform, counterRandomNormal and counterRandomExponential.
 * Includes the shared Philox module.
 */
export const COUNTER_RANDOM_STREAM_WGSL = /* wgsl */ `
${PHILOX_WGSL}

struct CounterRandomKey {
  seed: u32,
  scenario: u32,
  cell: u32,
  step: u32,
  draw: u32,
}

const COUNTER_RANDOM_ONE: u32 = ${COUNTER_RANDOM_SCALE}u;
const COUNTER_RANDOM_COSINE = array<u32, ${COUNTER_RANDOM_COSINE_COEFFICIENTS.length}>(
  ${COUNTER_RANDOM_COSINE_COEFFICIENTS.map(value => `${value}u`).join(', ')}
);

fn counterRandomWords(key: CounterRandomKey) -> vec4<u32> {
  let counter = vec4<u32>(key.cell, key.step, key.draw, ${COUNTER_RANDOM_DOMAIN}u);
  return philox4x32(counter, vec2<u32>(key.seed, key.scenario));
}

fn counterRandomMultiplyFixed(first: u32, second: u32) -> u32 {
  let product = philoxMulHiLo(first, second);
  let quotient = (product.x << 8u) | (product.y >> 24u);
  return quotient + ((product.y >> 23u) & 1u);
}

fn counterRandomNegativeLogFixed(word: u32) -> u32 {
  let numerator = ((word >> 9u) << 1u) | 1u;
  let shift = countLeadingZeros(numerator) - 8u;
  let delta = COUNTER_RANDOM_ONE - (numerator << shift);
  var tail = 0u;
  for (var divisor = ${COUNTER_RANDOM_LOG_DEGREE}u; divisor >= 2u; divisor--) {
    tail = COUNTER_RANDOM_ONE / divisor + counterRandomMultiplyFixed(delta, tail);
  }
  return shift * ${COUNTER_RANDOM_LOG_TWO}u + delta +
    counterRandomMultiplyFixed(delta, counterRandomMultiplyFixed(delta, tail));
}

fn counterRandomRadiusFixed(negativeLog: u32) -> u32 {
  let doubledLog = 2u * negativeLog;
  var root = 0u;
  var remainder = 0u;
  for (var pairCount = 27u; pairCount > 0u; pairCount--) {
    let pairIndex = pairCount - 1u;
    var pair = 0u;
    if (pairIndex >= 12u) {
      pair = (doubledLog >> (2u * (pairIndex - 12u))) & 3u;
    }
    remainder = 4u * remainder + pair;
    let trial = 4u * root + 1u;
    root *= 2u;
    if (remainder >= trial) {
      remainder -= trial;
      root += 1u;
    }
  }
  return root;
}

fn counterRandomFixedToFloat(magnitude: u32) -> f32 {
  // Explicit round-to-nearest-even before conversion. Convert an exactly representable integer
  // so the shader never depends on the rounding choice for an inexact integer-to-f32 conversion.
  if (magnitude < COUNTER_RANDOM_ONE) {
    return f32(magnitude) * (1.0 / f32(COUNTER_RANDOM_ONE));
  }
  let shift = firstLeadingBit(magnitude) - 23u;
  let significand = magnitude >> shift;
  let midpoint = 1u << (shift - 1u);
  let remainder = magnitude & ((1u << shift) - 1u);
  let carry = remainder > midpoint || (remainder == midpoint && (significand & 1u) != 0u);
  let rounded = (significand + select(0u, 1u, carry)) << shift;
  return f32(rounded) * (1.0 / f32(COUNTER_RANDOM_ONE));
}

fn counterRandomNormalFromWords(radiusWord: u32, angleWord: u32) -> f32 {
  let phase = angleWord >> 8u;
  let quadrant = phase >> 22u;
  let quarterPhase = (phase & 0x3fffffu) << 2u;
  let angle = select(quarterPhase, COUNTER_RANDOM_ONE - quarterPhase, (quadrant & 1u) != 0u);
  let angleSquared = counterRandomMultiplyFixed(angle, angle);
  var polynomial = 0u;
  for (var coefficientCount = ${COUNTER_RANDOM_COSINE_COEFFICIENTS.length}u; coefficientCount > 0u; coefficientCount--) {
    polynomial = COUNTER_RANDOM_COSINE[coefficientCount - 1u] -
      counterRandomMultiplyFixed(angleSquared, polynomial);
  }
  let correction = counterRandomMultiplyFixed(angleSquared, polynomial);
  let cosine = COUNTER_RANDOM_ONE - min(correction, COUNTER_RANDOM_ONE);
  let radius = counterRandomRadiusFixed(counterRandomNegativeLogFixed(radiusWord));
  let magnitude = counterRandomMultiplyFixed(radius, select(cosine, 0u, angle == COUNTER_RANDOM_ONE));
  let value = counterRandomFixedToFloat(magnitude);
  return select(value, -value, magnitude != 0u && ((quadrant + 1u) & 2u) != 0u);
}

fn counterRandomExponentialFromWord(word: u32) -> f32 {
  return counterRandomFixedToFloat(counterRandomNegativeLogFixed(word));
}

fn counterRandomUint32(key: CounterRandomKey) -> u32 {
  return counterRandomWords(key).x;
}

fn counterRandomUniform(key: CounterRandomKey) -> f32 {
  return philoxUnitFloat(counterRandomWords(key).x);
}

fn counterRandomNormal(key: CounterRandomKey) -> f32 {
  let words = counterRandomWords(key);
  return counterRandomNormalFromWords(words.z, words.w);
}

fn counterRandomExponential(key: CounterRandomKey) -> f32 {
  return counterRandomExponentialFromWord(counterRandomWords(key).y);
}
`;
