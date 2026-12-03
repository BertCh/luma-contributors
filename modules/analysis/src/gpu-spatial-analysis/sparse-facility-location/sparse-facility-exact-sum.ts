// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Units of 2^-298 preserve products of two binary32 values, including subnormals.
// The cutoff fallback also squares coordinates, which can exceed the cutoff by up
// to the spacing bound of a distinct, in-range pair of binary32 coordinates.
export const FACILITY_SUM_WORD_COUNT = 14;

export const FACILITY_EXACT_SUM_WGSL = /* wgsl */ `
const SUM_WORD_COUNT: u32 = ${FACILITY_SUM_WORD_COUNT}u;
alias FacilitySum = array<u32, ${FACILITY_SUM_WORD_COUNT}>;

fn addFacilitySum(first: FacilitySum, second: FacilitySum) -> FacilitySum {
  var result: FacilitySum;
  var carry = 0u;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let partial = first[word] + second[word];
    let withCarry = partial + carry;
    carry = select(0u, 1u, partial < first[word] || withCarry < partial);
    result[word] = withCarry;
  }
  return result;
}
fn subtractFacilitySum(first: FacilitySum, second: FacilitySum) -> FacilitySum {
  var result: FacilitySum;
  var borrow = 0u;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let partial = first[word] - second[word];
    let withBorrow = partial - borrow;
    borrow = select(0u, 1u, first[word] < second[word] || partial < borrow);
    result[word] = withBorrow;
  }
  return result;
}
fn getFacilitySignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}
fn getFacilityShift(bits: u32) -> u32 {
  return max(1u, (bits & 0x7fffffffu) >> 23u) - 1u;
}
fn encodeFacilityMagnitude(value: f32) -> FacilitySum {
  var result: FacilitySum;
  let bits = bitcast<u32>(value);
  let significand = getFacilitySignificand(bits);
  let shift = getFacilityShift(bits) + 149u;
  let word = shift / 32u;
  let bit = shift % 32u;
  result[word] = significand << bit;
  if (bit != 0u) {
    result[word + 1u] = significand >> (32u - bit);
  }
  return result;
}
fn encodeFacilityProduct(first: f32, second: f32) -> FacilitySum {
  var result: FacilitySum;
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let left = getFacilitySignificand(firstBits);
  let right = getFacilitySignificand(secondBits);
  // Multiply 24-bit integers in base 2^16, retaining all 48 product bits.
  let middle = (left >> 16u) * (right & 0xffffu) + (left & 0xffffu) * (right >> 16u);
  let lowProduct = (left & 0xffffu) * (right & 0xffffu);
  let low = lowProduct + (middle << 16u);
  let high = (left >> 16u) * (right >> 16u) + (middle >> 16u) + u32(low < lowProduct);
  let shift = getFacilityShift(firstBits) + getFacilityShift(secondBits);
  let word = shift / 32u;
  let bit = shift % 32u;
  result[word] = low << bit;
  result[word + 1u] = high << bit;
  if (bit != 0u) {
    result[word + 1u] |= low >> (32u - bit);
    if (word + 2u < SUM_WORD_COUNT) {
      result[word + 2u] = high >> (32u - bit);
    }
  }
  return result;
}
fn compareFacilitySum(first: FacilitySum, second: FacilitySum) -> i32 {
  var firstHigh = first[SUM_WORD_COUNT - 1u] ^ 0x80000000u;
  var secondHigh = second[SUM_WORD_COUNT - 1u] ^ 0x80000000u;
  for (var remaining = SUM_WORD_COUNT - 1u; remaining > 0u; remaining--) {
    if (firstHigh != secondHigh) { return select(-1, 1, firstHigh > secondHigh); }
    firstHigh = first[remaining - 1u];
    secondHigh = second[remaining - 1u];
  }
  if (firstHigh != secondHigh) { return select(-1, 1, firstHigh > secondHigh); }
  return 0;
}
`;

// Input is a nonnegative score magnitude. Round once to nearest, ties to even.
export const FACILITY_SUM_PUBLICATION_WGSL = /* wgsl */ `
fn roundFacilityMagnitude(value: FacilitySum) -> u32 {
  var leading = 0u;
  for (var remaining = SUM_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (value[word] != 0u) {
      leading = 32u * word + firstLeadingBit(value[word]);
      break;
    }
  }
  var shift = max(172u, leading) - 23u;
  let word = shift / 32u;
  let bit = shift % 32u;
  var significand = value[word] >> bit;
  if (bit != 0u && word + 1u < SUM_WORD_COUNT) {
    significand |= value[word + 1u] << (32u - bit);
  }
  let roundWord = (shift - 1u) / 32u;
  let roundBit = (shift - 1u) % 32u;
  let halfway = (value[roundWord] & (1u << roundBit)) != 0u;
  var sticky = (value[roundWord] & ((1u << roundBit) - 1u)) != 0u;
  for (var lower = 0u; lower < roundWord; lower++) {
    sticky = sticky || value[lower] != 0u;
  }
  significand += u32(halfway && (sticky || (significand & 1u) != 0u));
  if (significand < 0x800000u) { return significand; }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    shift++;
  }
  return ((shift - 148u) << 23u) | (significand & 0x7fffffu);
}
`;
