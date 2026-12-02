// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * The signed accumulator counts units of 2^-298, the smallest product of two float32
 * samples/settings. Two finite float32 factors have product below 2^256, so the highest
 * product bit is at most 553. Valid residuals have magnitude below 2^128, and even the
 * sum across a uint32 cell count is below 2^160. Eighteen words leave room for the sign.
 */
export const REPRESENTATION_ERROR_EXACT_WORD_COUNT = 18;

export const REPRESENTATION_ERROR_EXACT_WGSL = /* wgsl */ `
const EXACT_WORD_COUNT: u32 = ${REPRESENTATION_ERROR_EXACT_WORD_COUNT}u;
const FLOAT32_SIGN: u32 = 0x80000000u;
const FLOAT32_MAGNITUDE: u32 = 0x7fffffffu;
const FLOAT32_FRACTION: u32 = 0x007fffffu;
const FLOAT32_MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
const FLOAT32_INFINITY_BITS: u32 = 0x7f800000u;
const EXACT_UNIT_OFFSET: u32 = 298u;
const EXACT_SUBNORMAL_SHIFT: u32 = 149u;
const EXACT_MINIMUM_NORMAL_BIT: u32 = 172u;
const EXACT_MAXIMUM_NORMAL_BIT: u32 = 425u;
alias ExactErrorWords = array<u32, EXACT_WORD_COUNT>;

struct BinarySample {
  significand: u32,
  shift: u32,
  negative: u32,
}

fn decodeFloatSample(bits: u32) -> BinarySample {
  let magnitude = bits & FLOAT32_MAGNITUDE;
  let exponent = magnitude >> 23u;
  return BinarySample(
    (magnitude & FLOAT32_FRACTION) | select(0u, FLOAT32_MINIMUM_NORMAL_BITS, exponent != 0u),
    max(1u, exponent) + 148u,
    bits >> 31u
  );
}

fn decodeIntegerSample(bits: u32, signedSample: u32) -> BinarySample {
  let negative = signedSample & (bits >> 31u);
  return BinarySample(select(bits, 0u - bits, negative != 0u), EXACT_UNIT_OFFSET, negative);
}

fn addExactWords(first: ExactErrorWords, second: ExactErrorWords) -> ExactErrorWords {
  var result: ExactErrorWords;
  var carry = 0u;
  for (var word = 0u; word < EXACT_WORD_COUNT; word++) {
    let sum = first[word] + second[word];
    result[word] = sum + carry;
    carry = u32(sum < first[word] || result[word] < sum);
  }
  return result;
}

fn negateExactWords(input: ExactErrorWords) -> ExactErrorWords {
  var result: ExactErrorWords;
  var carry = 1u;
  for (var word = 0u; word < EXACT_WORD_COUNT; word++) {
    result[word] = ~input[word] + carry;
    carry = u32(carry != 0u && result[word] == 0u);
  }
  return result;
}

fn exactIsNegative(value: ExactErrorWords) -> bool {
  return (value[EXACT_WORD_COUNT - 1u] & FLOAT32_SIGN) != 0u;
}

fn placeExactProduct(low: u32, high: u32, shift: u32, negative: u32) -> ExactErrorWords {
  var result: ExactErrorWords;
  let word = shift / 32u;
  let bit = shift % 32u;
  result[word] = low << bit;
  result[word + 1u] = high << bit;
  if (bit != 0u) {
    result[word + 1u] |= low >> (32u - bit);
    result[word + 2u] = high >> (32u - bit);
  }
  if (negative != 0u) { return negateExactWords(result); }
  return result;
}

fn placeExactSample(sample: BinarySample) -> ExactErrorWords {
  return placeExactProduct(sample.significand, 0u, sample.shift, sample.negative);
}

struct SignificandProduct {
  low: u32,
  high: u32,
}

fn multiplySampleSignificands(first: u32, second: u32) -> SignificandProduct {
  let firstLow = first & 0xffffu;
  let firstHigh = first >> 16u;
  let secondLow = second & 0xffffu;
  let secondHigh = second >> 16u;
  let low = firstLow * secondLow;
  let crossFirst = firstLow * secondHigh;
  let crossSecond = firstHigh * secondLow;
  let carry = (low >> 16u) + (crossFirst & 0xffffu) + (crossSecond & 0xffffu);
  return SignificandProduct(
    (carry << 16u) | (low & 0xffffu),
    firstHigh * secondHigh + (crossFirst >> 16u) + (crossSecond >> 16u) + (carry >> 16u)
  );
}

fn calibrateExactSample(sample: BinarySample, scaleBits: u32, offsetBits: u32) -> ExactErrorWords {
  var value: ExactErrorWords;
  if (scaleBits == 0x3f800000u) {
    value = placeExactSample(sample);
  } else {
    let scale = decodeFloatSample(scaleBits);
    let product = multiplySampleSignificands(sample.significand, scale.significand);
    value = placeExactProduct(
      product.low, product.high,
      sample.shift + scale.shift - EXACT_UNIT_OFFSET,
      sample.negative ^ scale.negative
    );
  }
  if ((offsetBits & FLOAT32_MAGNITUDE) != 0u) {
    value = addExactWords(value, placeExactSample(decodeFloatSample(offsetBits)));
  }
  return value;
}

fn findHighestExactBit(magnitude: ExactErrorWords) -> i32 {
  for (var end = EXACT_WORD_COUNT; end > 0u; end--) {
    let word = magnitude[end - 1u];
    if (word != 0u) { return i32((end - 1u) * 32u + firstLeadingBit(word)); }
  }
  return -1;
}

fn getExactShiftedWord(magnitude: ExactErrorWords, shift: u32) -> u32 {
  let word = shift / 32u;
  let bit = shift % 32u;
  var result = magnitude[word] >> bit;
  if (bit != 0u && word + 1u < EXACT_WORD_COUNT) {
    result |= magnitude[word + 1u] << (32u - bit);
  }
  return result;
}

fn hasExactBitsBelow(magnitude: ExactErrorWords, count: u32) -> bool {
  let word = count / 32u;
  for (var lower = 0u; lower < word; lower++) {
    if (magnitude[lower] != 0u) { return true; }
  }
  return (magnitude[word] & ((1u << (count % 32u)) - 1u)) != 0u;
}

// Correctly rounded positive float32 bits, including subnormals, overflow and ties to even.
fn roundExactMagnitude(magnitude: ExactErrorWords, highestBit: i32, sticky: bool) -> u32 {
  if (highestBit < 0) { return 0u; }
  if (highestBit > i32(EXACT_MAXIMUM_NORMAL_BIT)) { return FLOAT32_INFINITY_BITS; }
  let normal = highestBit >= i32(EXACT_MINIMUM_NORMAL_BIT);
  let shift = select(EXACT_SUBNORMAL_SHIFT, u32(highestBit - 23), normal);
  var significand = getExactShiftedWord(magnitude, shift);
  let half = (getExactShiftedWord(magnitude, shift - 1u) & 1u) != 0u;
  if (half && (sticky || (significand & 1u) != 0u || hasExactBitsBelow(magnitude, shift - 1u))) {
    significand++;
  }
  if (!normal) { return significand; }
  return ((u32(highestBit) - EXACT_MINIMUM_NORMAL_BIT) << 23u) + significand;
}

fn exactMagnitudeIsAbove(magnitude: ExactErrorWords, limit: ExactErrorWords) -> bool {
  for (var end = EXACT_WORD_COUNT; end > 0u; end--) {
    let word = end - 1u;
    if (magnitude[word] != limit[word]) { return magnitude[word] > limit[word]; }
  }
  return false;
}

fn calibratedSampleFits(value: ExactErrorWords) -> bool {
  var magnitude = value;
  if (exactIsNegative(value)) { magnitude = negateExactWords(value); }
  let highestBit = findHighestExactBit(magnitude);
  if (highestBit < i32(EXACT_MAXIMUM_NORMAL_BIT)) { return true; }
  return roundExactMagnitude(magnitude, highestBit, false) < FLOAT32_INFINITY_BITS;
}

struct ExactMeanDivision {
  quotient: ExactErrorWords,
  remainder: u32,
}

fn divideExactMagnitude(magnitude: ExactErrorWords, divisor: u32) -> ExactMeanDivision {
  var quotient: ExactErrorWords;
  var remainder = 0u;
  for (var end = EXACT_WORD_COUNT; end > 0u; end--) {
    let offset = end - 1u;
    let word = magnitude[offset];
    if (word == 0u && remainder == 0u) { continue; }
    if (divisor <= 0xffffu) {
      // Two base-65536 steps cover every tile and small global grids.
      let high = (remainder << 16u) | (word >> 16u);
      let low = ((high % divisor) << 16u) | (word & 0xffffu);
      quotient[offset] = ((high / divisor) << 16u) | (low / divisor);
      remainder = low % divisor;
    } else {
      for (var bitEnd = 32u; bitEnd > 0u; bitEnd--) {
        let bit = bitEnd - 1u;
        let carry = (remainder & FLOAT32_SIGN) != 0u;
        let next = (remainder << 1u) | ((word >> bit) & 1u);
        let subtract = carry || next >= divisor;
        quotient[offset] |= u32(subtract) << bit;
        remainder = select(next, next - divisor, subtract);
      }
    }
  }
  return ExactMeanDivision(quotient, remainder);
}

fn encodeExactMean(sum: ExactErrorWords, count: u32) -> u32 {
  let negative = exactIsNegative(sum);
  var magnitude = sum;
  if (negative) { magnitude = negateExactWords(sum); }
  let divided = divideExactMagnitude(magnitude, count);
  return select(0u, FLOAT32_SIGN, negative) |
    roundExactMagnitude(divided.quotient, findHighestExactBit(divided.quotient), divided.remainder != 0u);
}

// Multiply normalized values, then shift their exponent using integer words. A final
// subnormal RMSE is encoded directly, independent of the device's flush-to-zero behavior.
fn encodeScaledRootMeanSquare(scale: f32, meanScaledSquare: f32) -> u32 {
  let scaleWord = bitcast<u32>(scale);
  let normalizedScale = bitcast<f32>((scaleWord & FLOAT32_FRACTION) | 0x3f800000u);
  var product = decodeFloatSample(bitcast<u32>(normalizedScale * sqrt(meanScaledSquare)));
  let exponentOffset = i32(scaleWord >> 23u) - 127;
  product.shift = u32(i32(product.shift) + exponentOffset);
  let magnitude = placeExactSample(product);
  return roundExactMagnitude(magnitude, findHighestExactBit(magnitude), false);
}
`;
