// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const GUIDED_SUM_WORD_COUNT = 11;

/**
 * A finite float32 is an integer multiple of 2^-149. A signed 320-bit accumulator holds
 * 277 magnitude bits for one sample and 32 more for the largest uint32 sample count.
 * The eleventh word counts eligible samples. Each axis can therefore add or subtract
 * prefixes without cancellation, overflow or a rounded intermediate mean.
 */
const GUIDED_SUM = /* wgsl */ `
const GUIDED_MAGNITUDE_WORDS = 10u;
const GUIDED_SUM_WORDS = 11u;
struct GuidedSum {
  words: array<u32, 10>,
  count: u32,
}

fn addGuidedSums(left: GuidedSum, right: GuidedSum) -> GuidedSum {
  var result: GuidedSum;
  var carry = 0u;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    let sum = left.words[word] + right.words[word];
    let total = sum + carry;
    carry = u32(sum < left.words[word] || total < sum);
    result.words[word] = total;
  }
  result.count = left.count + right.count;
  return result;
}

fn subtractGuidedSums(left: GuidedSum, right: GuidedSum) -> GuidedSum {
  var result: GuidedSum;
  var borrow = 0u;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    let difference = left.words[word] - right.words[word];
    let total = difference - borrow;
    borrow = u32(left.words[word] < right.words[word] || difference < borrow);
    result.words[word] = total;
  }
  result.count = left.count - right.count;
  return result;
}
`;

const WRITE_GUIDED_SUM = /* wgsl */ `
fn writeGuidedSum(index: u32, value: GuidedSum) {
  let first = resultOffset + index * GUIDED_SUM_WORDS;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    result[first + word] = value.words[word];
  }
  result[first + GUIDED_MAGNITUDE_WORDS] = value.count;
}
`;

const READ_GUIDED_SUM = /* wgsl */ `
fn readGuidedSum(index: u32) -> GuidedSum {
  let first = sourceOffset + index * GUIDED_SUM_WORDS;
  var value: GuidedSum;
  value.words[0] = source[first];
  value.words[1] = source[first + 1u];
  value.words[2] = source[first + 2u];
  value.words[3] = source[first + 3u];
  value.words[4] = source[first + 4u];
  value.words[5] = source[first + 5u];
  value.words[6] = source[first + 6u];
  value.words[7] = source[first + 7u];
  value.words[8] = source[first + 8u];
  value.words[9] = source[first + 9u];
  value.count = source[first + GUIDED_MAGNITUDE_WORDS];
  return value;
}
`;

export const ENCODE_GUIDED_SUM =
  GUIDED_SUM +
  WRITE_GUIDED_SUM +
  IS_FINITE_VALUE_WGSL +
  /* wgsl */ `
override FIRST_SAMPLE: u32;
fn encodeGuidedSample(value: f32) -> GuidedSum {
  var result: GuidedSum;
  if (!isFiniteValue(value)) { return result; }
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  result.words[word] = significand << offset;
  if (offset != 0u) { result.words[word + 1u] = significand >> (32u - offset); }
  if ((bits >> 31u) != 0u) {
    var zero: GuidedSum;
    result = subtractGuidedSums(zero, result);
  }
  result.count = 1u;
  return result;
}
`;

export const GUIDED_AXIS_DECLARATIONS =
  GUIDED_SUM +
  READ_GUIDED_SUM +
  WRITE_GUIDED_SUM +
  /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override VERTICAL: bool;
fn axisCoordinate(index: u32) -> u32 {
  return select(index % WIDTH, index / WIDTH % HEIGHT, VERTICAL);
}
fn axisStride() -> u32 { return select(1u, WIDTH, VERTICAL); }
fn axisLength() -> u32 { return select(WIDTH, HEIGHT, VERTICAL); }
`;

export const GUIDED_DIRECT_SUM = /* wgsl */ `
let coordinate = axisCoordinate(index);
let stride = axisStride();
let before = min(coordinate, RADIUS);
let after = min(axisLength() - 1u - coordinate, RADIUS);
let first = index - before * stride;
var total: GuidedSum;
for (var tap = 0u; tap < before + after + 1u; tap++) {
  total = addGuidedSums(total, readGuidedSum(first + tap * stride));
}
writeGuidedSum(index, total);
`;

export const GUIDED_PREFIX_SUM = /* wgsl */ `
var total = readGuidedSum(index);
if (axisCoordinate(index) >= DISTANCE) {
  total = addGuidedSums(total, readGuidedSum(index - DISTANCE * axisStride()));
}
writeGuidedSum(index, total);
`;

export const GUIDED_PREFIX_WINDOW = /* wgsl */ `
let coordinate = axisCoordinate(index);
let stride = axisStride();
let right = min(axisLength() - 1u - coordinate, RADIUS);
var total = readGuidedSum(index + right * stride);
if (coordinate > RADIUS) {
  total = subtractGuidedSums(total, readGuidedSum(index - (RADIUS + 1u) * stride));
}
writeGuidedSum(index, total);
`;

/** Divide before rounding, including for subnormals and sums above the float32 range. */
export const DECODE_GUIDED_MEAN =
  GUIDED_SUM +
  READ_GUIDED_SUM +
  GET_NAN_WGSL +
  /* wgsl */ `
override FIRST_SAMPLE: u32;
fn guidedSumBit(value: GuidedSum, position: u32) -> u32 {
  return (value.words[position / 32u] >> (position % 32u)) & 1u;
}
fn guidedSumHasLowerBits(value: GuidedSum, position: u32) -> bool {
  let lastWord = position / 32u;
  for (var word = 0u; word < lastWord; word++) {
    if (value.words[word] != 0u) { return true; }
  }
  return (value.words[lastWord] & ((1u << (position % 32u)) - 1u)) != 0u;
}
fn guidedMean(total: GuidedSum) -> f32 {
  if (total.count == 0u) { return getNaN(); }
  let sign = total.words[9] & 0x80000000u;
  var magnitude = total;
  if (sign != 0u) {
    var zero: GuidedSum;
    magnitude = subtractGuidedSums(zero, total);
  }
  var leadingWord = 9u;
  while (leadingWord > 0u && magnitude.words[leadingWord] == 0u) { leadingWord--; }
  let leading = magnitude.words[leadingWord];
  if (leading == 0u) { return 0.0; }

  var position = leadingWord * 32u + firstLeadingBit(leading);
  var remainder = 0u;
  var significand = 0u;
  // At most 32 divisor bits and 24 significand bits are needed.
  loop {
    let doubled = (remainder << 1u) | guidedSumBit(magnitude, position);
    let quotientBit = (remainder >> 31u) != 0u || doubled >= total.count;
    remainder = doubled - select(0u, total.count, quotientBit);
    significand = (significand << 1u) | u32(quotientBit);
    if (significand >= 0x800000u || position == 0u) { break; }
    position--;
  }

  var nextBit = 0u;
  var sticky = false;
  if (position > 0u) {
    nextBit = guidedSumBit(magnitude, position - 1u);
    sticky = guidedSumHasLowerBits(magnitude, position - 1u);
  }
  let doubled = (remainder << 1u) | nextBit;
  if ((remainder >> 31u) != 0u || doubled > total.count ||
      (doubled == total.count && (sticky || (significand & 1u) != 0u))) {
    significand++;
  }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    position++;
  }
  // At position zero the integer quotient can be subnormal or the first normal bin.
  if (significand < 0x800000u) { return bitcast<f32>(sign | significand); }
  let exponent = position + 1u;
  return bitcast<f32>(sign | (exponent << 23u) | (significand & 0x7fffffu));
}
`;
