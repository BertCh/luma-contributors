// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Rounds an unsigned route cost to IEEE binary32 bits. The shader supplies SUM_WORDS and
 * INFINITY_BITS from the shared tour score layout. Words are little-endian in units of 2^-149.
 * @internal
 */
export const EXACT_ROUTE_COST_ROUND_WGSL = /* wgsl */ `
fn roundExactRouteCostMagnitude(magnitude: ptr<function, array<u32, SUM_WORDS>>) -> u32 {
  var word = SUM_WORDS;
  var highWord = 0u;
  // contract-allow: locates the highest set bit in a fixed nine-word route cost.
  loop {
    if (word == 0u) { return 0u; }
    word--;
    highWord = (*magnitude)[word];
    if (highWord != 0u) { break; }
  }
  let highestBit = word * 32u + firstLeadingBit(highWord);
  // This range covers subnormals and the first normal binade without rounding.
  if (highestBit <= 23u) { return highWord; }
  if (highestBit > 276u) { return INFINITY_BITS; }

  let shift = highestBit - 23u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var significand = (*magnitude)[firstWord] >> bit;
  if (bit != 0u) {
    significand |= (*magnitude)[firstWord + 1u] << (32u - bit);
  }
  significand &= 0x00ffffffu;

  let halfway = shift - 1u;
  let halfwayWord = halfway / 32u;
  let halfwayMask = 1u << (halfway % 32u);
  let halfwayBits = (*magnitude)[halfwayWord];
  if ((halfwayBits & halfwayMask) != 0u) {
    var sticky = (halfwayBits & (halfwayMask - 1u)) != 0u;
    // contract-allow: checks the low words of a fixed nine-word route cost for ties-to-even.
    for (var lowerWord = 0u; lowerWord < halfwayWord; lowerWord++) {
      sticky = sticky || (*magnitude)[lowerWord] != 0u;
    }
    significand += u32(sticky || (significand & 1u) != 0u);
  }
  // The leading significand bit contributes one to the biased exponent. A rounding carry
  // contributes another, including the carry to infinity.
  return (shift << 23u) + significand;
}
`;
