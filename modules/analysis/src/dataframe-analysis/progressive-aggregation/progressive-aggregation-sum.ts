// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Eight little-endian words hold a signed total in units of 2^-149. The largest absolute total
 * is 2^64 * 2^24 = 2^88, which occupies 238 magnitude bits at this scale.
 */
export const PROGRESSIVE_SUM_WORD_COUNT = 8;

const SUM_WORDS_WGSL = /* wgsl */ `
const SUM_WORD_COUNT = ${PROGRESSIVE_SUM_WORD_COUNT}u;
alias ProgressiveSumWords = array<u32, SUM_WORD_COUNT>;
`;

/** Accumulate every admitted binary32 bit pattern exactly, including subnormals. */
export const PROGRESSIVE_SUM_ADD_WGSL = /* wgsl */ `
${SUM_WORDS_WGSL}

fn addProgressiveValue(groupIndex: u32, valueBits: u32) {
  let exponent = (valueBits >> 23u) & 0xffu;
  let significand = (valueBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }

  let shift = max(1u, exponent) - 1u;
  let firstWord = shift / 32u;
  let bitShift = shift % 32u;
  let lowWord = significand << bitShift;
  // Two shifts make the high word zero when bitShift is zero, without a shift by 32.
  let highWord = (significand >> 1u) >> (31u - bitShift);
  let negative = (valueBits >> 31u) != 0u;
  let firstAddress = sumWordsOffset + groupIndex * SUM_WORD_COUNT;
  var carry = 0u;
  // Each atomic add/subtract behaves as an independent limb operation. Each wrap contributes
  // one carry/borrow to the next word, regardless of interleaving with other invocations.
  for (var word = firstWord; word < SUM_WORD_COUNT; word++) {
    var part = select(0u, highWord, word == firstWord + 1u);
    if (word == firstWord) { part = lowWord; }
    let addend = part + carry;
    carry = u32(addend < part);
    if (addend != 0u) {
      if (negative) {
        let old = atomicSub(&sumWords[firstAddress + word], addend);
        carry += u32(old < addend);
      } else {
        let old = atomicAdd(&sumWords[firstAddress + word], addend);
        carry += u32(old > 0xffffffffu - addend);
      }
    }
    if (word > firstWord && carry == 0u) { break; }
  }
}
`;

/** Scale the exact integer by a rational and round the result to binary32, ties to even. */
export const PROGRESSIVE_SUM_PUBLISH_WGSL = /* wgsl */ `
${SUM_WORDS_WGSL}

struct ProgressiveMagnitude {
  words: ProgressiveSumWords,
  sign: u32
}

fn getProgressiveMagnitude(groupIndex: u32) -> ProgressiveMagnitude {
  let firstAddress = sumWordsOffset + groupIndex * SUM_WORD_COUNT;
  let sign = sumWords[firstAddress + SUM_WORD_COUNT - 1u] & 0x80000000u;
  var words: ProgressiveSumWords;
  var carry = u32(sign != 0u);
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let rawWord = sumWords[firstAddress + word];
    let inverted = select(rawWord, ~rawWord, sign != 0u);
    words[word] = inverted + carry;
    carry = u32(words[word] < inverted);
  }
  return ProgressiveMagnitude(words, sign);
}

fn roundProgressiveTotal(magnitude: ProgressiveMagnitude, multiplier: u32, divisor: u32) -> u32 {
  var quotient = magnitude.words;
  var remainder = 0u;
  if (multiplier > 1u) {
    // Multiply low to high in base 256. multiplier <= 2^24, so each digit product
    // plus carry fits u32. Keep the extra high word as the initial division remainder.
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      let inputWord = quotient[word];
      var productWord = 0u;
      for (var digitShift = 0u; digitShift < 32u; digitShift += 8u) {
        let digit = (inputWord >> digitShift) & 0xffu;
        let product = digit * multiplier + remainder;
        productWord |= (product & 0xffu) << digitShift;
        remainder = product >> 8u;
      }
      quotient[word] = productWord;
    }
    // The scaled sum is at most N * 2^64 because the group has at most prefixCount
    // observations. Its quotient fits in 238 bits, so the high word is less than divisor.
  }
  if (divisor > 1u) {
    // Divide high to low in base 256. divisor <= 2^24, so remainder * 256 + digit fits u32.
    for (var remainingWords = SUM_WORD_COUNT; remainingWords > 0u; remainingWords--) {
      let word = remainingWords - 1u;
      let numerator = quotient[word];
      var divided = 0u;
      for (var remainingDigits = 4u; remainingDigits > 0u; remainingDigits--) {
        let digitShift = (remainingDigits - 1u) * 8u;
        let value = (remainder << 8u) | ((numerator >> digitShift) & 0xffu);
        let digit = value / divisor;
        remainder = value - digit * divisor;
        divided |= digit << digitShift;
      }
      quotient[word] = divided;
    }
  }

  var leading = 0u;
  for (var remainingWords = SUM_WORD_COUNT; remainingWords > 0u; remainingWords--) {
    let word = remainingWords - 1u;
    if (quotient[word] != 0u) {
      leading = word * 32u + firstLeadingBit(quotient[word]);
      break;
    }
  }
  var shift = max(23u, leading) - 23u;
  let firstWord = shift / 32u;
  let bitShift = shift % 32u;
  var significand = quotient[firstWord] >> bitShift;
  if (bitShift != 0u && firstWord + 1u < SUM_WORD_COUNT) {
    significand |= quotient[firstWord + 1u] << (32u - bitShift);
  }
  if (shift == 0u) {
    let complement = divisor - remainder;
    significand += u32(remainder > complement ||
      (remainder == complement && (significand & 1u) != 0u));
  } else {
    let roundWord = (shift - 1u) / 32u;
    let roundBit = (shift - 1u) % 32u;
    let halfway = (quotient[roundWord] & (1u << roundBit)) != 0u;
    var sticky = remainder != 0u || (quotient[roundWord] & ((1u << roundBit) - 1u)) != 0u;
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      if (word >= roundWord) { break; }
      sticky = sticky || quotient[word] != 0u;
    }
    significand += u32(halfway && (sticky || (significand & 1u) != 0u));
  }

  if (significand < 0x800000u) { return magnitude.sign | significand; }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    shift++;
  }
  return magnitude.sign | ((shift + 1u) << 23u) | (significand & 0x7fffffu);
}
`;
