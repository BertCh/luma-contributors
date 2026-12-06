// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Exact sign fallback for voxel plane comparisons. A finite binary32 is a 24-bit integer times
 * 2^(max(exponentWord, 1) - 150). Three such factors span bits 0–830 in units of 2^-447.
 * Seventy-one base-4096 words cover carries from a tetrahedron determinant and an
 * integer grid-plane offset up to 8192.
 * Positive and negative terms are accumulated separately to avoid sign-extension on each add.
 */
export const VOXEL_PLANE_ARITHMETIC_WGSL = /* wgsl */ `
alias VoxelMagnitude = array<u32, 71>;
struct VoxelSum {
  positive: VoxelMagnitude,
  negative: VoxelMagnitude,
}

// Factor words contain the exponent shift plus sign, and the unsigned significand.
fn getVoxelFactor(value: f32) -> vec2u {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 0xffu;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let signWord = select(0u, 0x100u, (bits & 0x80000000u) != 0u);
  return vec2u((max(exponent, 1u) - 1u) | signWord, significand);
}

// Multiply three binary32 significands as six base-4096 digits. All partial products and carries
// fit in u32. No floating-point arithmetic participates past the bitcasts.
fn addScaledVoxelProduct(sum: ptr<function, VoxelSum>, values: vec3f, multiplier: u32, subtract: bool) {
  let firstFactor = getVoxelFactor(values.x);
  let secondFactor = getVoxelFactor(values.y);
  let thirdFactor = getVoxelFactor(values.z);
  if (multiplier == 0u || firstFactor.y == 0u || secondFactor.y == 0u || thirdFactor.y == 0u) { return; }
  let firstLow = firstFactor.y & 0xfffu;
  let firstHigh = firstFactor.y >> 12u;
  let secondLow = secondFactor.y & 0xfffu;
  let secondHigh = secondFactor.y >> 12u;
  let thirdLow = thirdFactor.y & 0xfffu;
  let thirdHigh = thirdFactor.y >> 12u;

  let pairLow = firstLow * secondLow;
  let pairMiddle = firstHigh * secondLow + firstLow * secondHigh + (pairLow >> 12u);
  let pairHigh = firstHigh * secondHigh + (pairMiddle >> 12u);
  let pair = vec4u(pairLow & 0xfffu, pairMiddle & 0xfffu, pairHigh & 0xfffu, pairHigh >> 12u);
  let first = pair.x * thirdLow;
  let second = pair.y * thirdLow + pair.x * thirdHigh + (first >> 12u);
  let third = pair.z * thirdLow + pair.y * thirdHigh + (second >> 12u);
  let fourth = pair.w * thirdLow + pair.z * thirdHigh + (third >> 12u);
  let fifth = pair.w * thirdHigh + (fourth >> 12u);
  var digits = array<u32, 6>(
    first & 0xfffu, second & 0xfffu, third & 0xfffu,
    fourth & 0xfffu, fifth & 0xfffu, fifth >> 12u
  );

  let shift = (firstFactor.x & 0xffu) + (secondFactor.x & 0xffu) + (thirdFactor.x & 0xffu);
  let negative = (((firstFactor.x ^ secondFactor.x ^ thirdFactor.x) & 0x100u) != 0u) != subtract;
  let start = shift / 12u;
  let bit = shift % 12u;
  var multiplicationCarry = 0u;
  var carry = 0u;
  for (var slot = start; slot < 71u; slot++) {
    let relative = slot - start;
    var digit = 0u;
    if (relative < 6u) {
      digit = digits[relative];
    } else if ((carry | multiplicationCarry) == 0u) {
      break;
    }
    let scaled = digit * multiplier + multiplicationCarry;
    multiplicationCarry = scaled >> 12u;
    let term = (scaled & 0xfffu) << bit;
    let prior = select((*sum).positive[slot], (*sum).negative[slot], negative);
    let total = prior + term + carry;
    carry = total >> 12u;
    if (negative) {
      (*sum).negative[slot] = total & 0xfffu;
    } else {
      (*sum).positive[slot] = total & 0xfffu;
    }
  }
}

fn addVoxelProduct(sum: ptr<function, VoxelSum>, values: vec3f, subtract: bool) {
  addScaledVoxelProduct(sum, values, 1u, subtract);
}

fn voxelSumSign(sum: ptr<function, VoxelSum>) -> i32 {
  for (var remaining = 71u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let positive = (*sum).positive[word];
    let negative = (*sum).negative[word];
    if (positive != negative) { return select(-1, 1, positive > negative); }
  }
  return 0;
}
`;
