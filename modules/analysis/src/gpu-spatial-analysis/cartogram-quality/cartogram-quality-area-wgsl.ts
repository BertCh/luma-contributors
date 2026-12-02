// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Shoelace sums as signed integers in units of 2^-298, the square of the float32 lattice
 * spacing. With coordinates bounded by 1e9 and at most 1024 vertices, 384 bits cover
 * every intermediate (including the sign). Requires multiply24 from EXACT_ORIENTATION_WGSL.
 */
export const CARTOGRAM_EXACT_AREA_WGSL = /* wgsl */ `
const AREA_WORD_COUNT: u32 = 12u;
alias AreaSum = array<u32, 12>;

fn addAreaProduct(sum: ptr<function, AreaSum>, first: f32, second: f32, subtract: bool) {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstMagnitude = firstBits & 0x7fffffffu;
  let secondMagnitude = secondBits & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return; }
  let product = multiply24(
    0x800000u | (firstMagnitude & 0x7fffffu),
    0x800000u | (secondMagnitude & 0x7fffffu)
  );
  let shift = (firstMagnitude >> 23u) + (secondMagnitude >> 23u) - 2u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var words = vec3u(product.x << bit, product.y << bit, 0u);
  if (bit != 0u) {
    words.y |= product.x >> (32u - bit);
    words.z = product.y >> (32u - bit);
  }
  let negative = subtract != (((firstBits ^ secondBits) >> 31u) != 0u);
  let mask = select(0u, 0xffffffffu, negative);
  var carry = u32(negative);
  for (var word = firstWord; word < AREA_WORD_COUNT; word++) {
    let relative = word - firstWord;
    var addend = 0u;
    if (relative < 3u) { addend = words[relative]; }
    else if (carry == u32(negative)) { break; }
    let previous = (*sum)[word];
    let partial = previous + (addend ^ mask);
    let total = partial + carry;
    (*sum)[word] = total;
    carry = u32(partial < previous || total < partial);
  }
}

fn negativeArea(sum: AreaSum) -> bool {
  return (sum[AREA_WORD_COUNT - 1u] >> 31u) != 0u;
}

fn addRingArea(sum: ptr<function, AreaSum>, ring: AreaSum, subtract: bool) {
  let mask = select(0u, 0xffffffffu, subtract);
  var carry = u32(subtract);
  for (var word = 0u; word < AREA_WORD_COUNT; word++) {
    let previous = (*sum)[word];
    let partial = previous + (ring[word] ^ mask);
    let total = partial + carry;
    (*sum)[word] = total;
    carry = u32(partial < previous || total < partial);
  }
}

// Round only after the signed ring areas have been combined. The exponent also halves
// the doubled shoelace area. Values below the normal range cannot reach the area floor.
fn roundArea(sum: AreaSum) -> f32 {
  var lowestBit = 0u;
  var highestWord = 0u;
  var leading = 0u;
  var preceding = 0u;
  var lower = 0u;
  for (var word = 0u; word < AREA_WORD_COUNT; word++) {
    let value = sum[word];
    if (value != 0u) {
      if (leading == 0u) { lowestBit = word * 32u + countTrailingZeros(value); }
      highestWord = word;
      leading = value;
      lower = preceding;
    }
    preceding = value;
  }
  if (leading == 0u) { return 0.0; }
  let wordBit = 31u - countLeadingZeros(leading);
  let highestBit = highestWord * 32u + wordBit;
  if (highestBit < 173u) { return 0.0; }
  var significantAndGuard = leading >> (max(wordBit, 24u) - 24u);
  if (wordBit < 24u) {
    let shift = 24u - wordBit;
    significantAndGuard = (leading << shift) | (lower >> (32u - shift));
  }
  let significant = significantAndGuard >> 1u;
  let roundUp = (significantAndGuard & 1u) != 0u &&
    ((significant & 1u) != 0u || lowestBit < highestBit - 24u);
  let rounded = significant + u32(roundUp);
  let exponent = highestBit - (299u - 127u) + (rounded >> 24u);
  return bitcast<f32>((exponent << 23u) | (rounded & 0x7fffffu));
}
`;
