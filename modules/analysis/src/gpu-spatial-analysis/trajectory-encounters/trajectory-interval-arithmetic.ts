// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';

// Emit both array sizes as literals because wgsl_reflect folds the unsigned product as f32.
const INTERVAL_DIGITS = 32;

/**
 * Dyadic arithmetic for the uncommon trajectory interval recovery path. Each number is a
 * signed range of base-65536 digits with a separate scale. Keeping 512 bits before projection
 * preserves cancellation between comparable products while retaining very small offsets on
 * long diagonals. Operations spanning more digits retain the leading digits. Integer products
 * and carries avoid reliance on fused operations or float error-free transformations.
 *
 * @internal
 */
export const TRAJECTORY_INTERVAL_ARITHMETIC_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
const INTERVAL_DIGITS: u32 = ${INTERVAL_DIGITS}u;
const INTERVAL_SCRATCH_DIGITS: u32 = ${2 * INTERVAL_DIGITS}u;
alias IntervalDigits = array<u32, INTERVAL_DIGITS>;
alias IntervalScratchDigits = array<u32, INTERVAL_SCRATCH_DIGITS>;
struct IntervalNumber {
  digits: IntervalDigits,
  first: i32,
  count: u32,
  negative: u32,
}
struct IntervalPoint {
  x: IntervalNumber,
  y: IntervalNumber,
}

fn getIntervalDigit(value: IntervalNumber, place: i32) -> u32 {
  let offset = place - value.first;
  if (offset < 0 || offset >= i32(value.count)) { return 0u; }
  var digits = value.digits;
  return digits[u32(offset)];
}

fn packIntervalNumber(
  digits: ptr<function, IntervalScratchDigits>, first: i32, count: u32, negative: u32
) -> IntervalNumber {
  var end = count;
  loop {
    if (end == 0u) { return IntervalNumber(); }
    if ((*digits)[end - 1u] != 0u) { break; }
    end -= 1u;
  }
  var start = end - min(end, INTERVAL_DIGITS);
  while ((*digits)[start] == 0u) { start += 1u; }
  let digitCount = end - start;
  var packed: IntervalDigits;
  for (var index = 0u; index < digitCount; index++) {
    packed[index] = (*digits)[start + index];
  }
  return IntervalNumber(packed, first + i32(start), digitCount, negative);
}

// Convert integer significand * 2^exponent, including subnormal float encodings.
fn getIntervalInteger(significand: u32, exponent: i32, negative: u32) -> IntervalNumber {
  let shift = u32(exponent & 15);
  var digits: IntervalScratchDigits;
  let lower = (significand & 0xffffu) << shift;
  let upper = ((significand >> 16u) << shift) | (lower >> 16u);
  digits[0] = lower & 0xffffu;
  digits[1] = upper & 0xffffu;
  digits[2] = upper >> 16u;
  return packIntervalNumber(&digits, (exponent - i32(shift)) / 16, 3u, negative);
}
fn getIntervalNumber(value: f32, exponent: i32) -> IntervalNumber {
  let bits = bitcast<u32>(value);
  let biased = (bits >> 23u) & 255u;
  if (biased == 255u) { return IntervalNumber(); }
  let significand = (bits & 0x7fffffu) | select(0x800000u, 0u, biased == 0u);
  return getIntervalInteger(significand, exponent + i32(max(1u, biased)) - 150, bits >> 31u);
}
fn negateIntervalNumber(value: IntervalNumber) -> IntervalNumber {
  var result = value;
  if (result.count != 0u) { result.negative ^= 1u; }
  return result;
}
fn compareIntervalMagnitudes(first: IntervalNumber, second: IntervalNumber) -> i32 {
  if (first.count == 0u) { return select(-1, 0, second.count == 0u); }
  if (second.count == 0u) { return 1; }
  let firstEnd = first.first + i32(first.count);
  let secondEnd = second.first + i32(second.count);
  if (firstEnd != secondEnd) { return select(-1, 1, firstEnd > secondEnd); }
  let start = min(first.first, second.first);
  for (var place = firstEnd - 1; place >= start; place--) {
    let left = getIntervalDigit(first, place);
    let right = getIntervalDigit(second, place);
    if (left != right) { return select(-1, 1, left > right); }
  }
  return 0;
}
fn addIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let subtract = first.negative != second.negative;
  var larger = first;
  var smaller = second;
  if (subtract && compareIntervalMagnitudes(first, second) < 0) {
    larger = second;
    smaller = first;
  }
  let end = max(first.first + i32(first.count), second.first + i32(second.count));
  // Leave one extra digit for the final carry. The scratch also holds full-width products.
  let start = max(min(first.first, second.first), end - i32(INTERVAL_SCRATCH_DIGITS - 1u));
  var digits: IntervalScratchDigits;
  var carry = 0u;
  let count = u32(end - start);
  for (var index = 0u; index < count; index++) {
    let place = start + i32(index);
    let left = getIntervalDigit(larger, place);
    let right = getIntervalDigit(smaller, place);
    if (subtract) {
      let subtrahend = right + carry;
      digits[index] = (left - subtrahend) & 0xffffu;
      carry = select(0u, 1u, left < subtrahend);
    } else {
      let sum = left + right + carry;
      digits[index] = sum & 0xffffu;
      carry = sum >> 16u;
    }
  }
  digits[count] = carry;
  return packIntervalNumber(&digits, start, count + 1u, larger.negative);
}
fn subtractIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  return addIntervalNumbers(first, negateIntervalNumber(second));
}
fn multiplyIntervalNumbers(first: IntervalNumber, second: IntervalNumber) -> IntervalNumber {
  if (first.count == 0u || second.count == 0u) { return IntervalNumber(); }
  var left = first.digits;
  var right = second.digits;
  var digits: IntervalScratchDigits;
  for (var firstIndex = 0u; firstIndex < first.count; firstIndex++) {
    let multiplier = left[firstIndex];
    if (multiplier == 0u) { continue; }
    var carry = 0u;
    for (var secondIndex = 0u; secondIndex < second.count; secondIndex++) {
      let place = firstIndex + secondIndex;
      // 65535^2 + 65535 + 65535 == 0xffffffff: every partial fits u32.
      let total = multiplier * right[secondIndex] + digits[place] + carry;
      digits[place] = total & 0xffffu;
      carry = total >> 16u;
    }
    digits[firstIndex + second.count] = carry;
  }
  return packIntervalNumber(&digits, first.first + second.first, first.count + second.count,
    first.negative ^ second.negative);
}
fn getIntervalPoint(point: vec2<f32>) -> IntervalPoint {
  return IntervalPoint(getIntervalNumber(point.x, 0), getIntervalNumber(point.y, 0));
}
fn addIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalPoint {
  return IntervalPoint(addIntervalNumbers(first.x, second.x), addIntervalNumbers(first.y, second.y));
}
fn subtractIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalPoint {
  return IntervalPoint(subtractIntervalNumbers(first.x, second.x), subtractIntervalNumbers(first.y, second.y));
}
fn scaleIntervalPoint(point: IntervalPoint, factor: IntervalNumber) -> IntervalPoint {
  return IntervalPoint(multiplyIntervalNumbers(point.x, factor), multiplyIntervalNumbers(point.y, factor));
}
fn dotIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalNumber {
  return addIntervalNumbers(multiplyIntervalNumbers(first.x, second.x), multiplyIntervalNumbers(first.y, second.y));
}
fn crossIntervalPoints(first: IntervalPoint, second: IntervalPoint) -> IntervalNumber {
  return subtractIntervalNumbers(multiplyIntervalNumbers(first.x, second.y), multiplyIntervalNumbers(first.y, second.x));
}
fn squareIntervalNumber(value: IntervalNumber) -> IntervalNumber {
  return multiplyIntervalNumbers(value, value);
}

// Round to the nearest 24-bit significand (ties to even), without materializing its exponent.
fn scaleIntervalNumber(value: IntervalNumber) -> PlanarDistanceValue {
  if (value.count == 0u) { return PlanarDistanceValue(0.0, 0); }
  let top = value.first + i32(value.count) - 1;
  let upper = getIntervalDigit(value, top);
  let middle = getIntervalDigit(value, top - 1);
  let lower = getIntervalDigit(value, top - 2);
  let shift = countLeadingZeros(upper) - 16u;
  let leading = (upper << (shift + 16u)) | (middle << shift) | (lower >> (16u - shift));
  var significand = leading >> 8u;
  if ((leading & 255u) == 128u) {
    var sticky = (lower & ((1u << (16u - shift)) - 1u)) != 0u;
    for (var place = top - 3; place >= value.first && !sticky; place--) {
      sticky = getIntervalDigit(value, place) != 0u;
    }
    if (sticky || (significand & 1u) != 0u) { significand += 1u; }
  } else if ((leading & 255u) > 128u) {
    significand += 1u;
  }
  let magnitude = f32(significand) * 5.960464477539063e-8;
  return getPlanarDistanceValue(select(magnitude, -magnitude, value.negative != 0u),
    top * 16 + i32(16u - shift));
}
fn sqrtIntervalNumber(value: IntervalNumber) -> PlanarDistanceValue {
  let scaled = scaleIntervalNumber(value);
  let odd = scaled.exponent & 1;
  return getPlanarDistanceValue(sqrt(scaled.significand * select(1.0, 2.0, odd != 0)),
    (scaled.exponent - odd) / 2);
}
fn divideIntervalScales(numerator: PlanarDistanceValue, denominator: PlanarDistanceValue) -> PlanarDistanceValue {
  return getPlanarDistanceValue(numerator.significand / denominator.significand,
    numerator.exponent - denominator.exponent);
}
fn addIntervalClock(base: IntervalNumber, local: PlanarDistanceValue) -> f32 {
  let sum = addIntervalNumbers(base, getIntervalNumber(local.significand, local.exponent));
  if (sum.negative != 0u) {
    return -convertPlanarDistanceValue(scaleIntervalNumber(negateIntervalNumber(sum)));
  }
  return convertPlanarDistanceValue(scaleIntervalNumber(sum));
}
`;
