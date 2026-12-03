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

export const VOXEL_GRID_COMPARISON_WGSL = /* wgsl */ `
${VOXEL_PLANE_ARITHMETIC_WGSL}
fn compareVoxelCoordinates(first: f32, second: f32) -> i32 {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstMagnitude = firstBits & 0x7fffffffu;
  let secondMagnitude = secondBits & 0x7fffffffu;
  let firstNegative = (firstBits & 0x80000000u) != 0u && firstMagnitude != 0u;
  let secondNegative = (secondBits & 0x80000000u) != 0u && secondMagnitude != 0u;
  if (firstNegative != secondNegative) { return select(1, -1, firstNegative); }
  if (firstMagnitude == secondMagnitude) { return 0; }
  return select(-1, 1, (firstMagnitude > secondMagnitude) != firstNegative);
}

// Sign of value - (origin + size * offset). The integer fallback covers near boundaries,
// subnormal coordinates and products or differences outside the finite f32 range.
fn compareVoxelPlane(value: f32, origin: f32, size: f32, offset: f32) -> i32 {
  if (offset == 0.0) {
    return compareVoxelCoordinates(value, origin);
  }
  if (max(max(abs(value), abs(origin)), size) < 1.0e30) {
    let displacement = size * offset;
    let distance = (value - origin) - displacement;
    let error = max(1.0e-30, 0.000002 * (abs(value) + abs(origin) + abs(displacement)));
    if (abs(distance) > error) { return select(-1, 1, distance > 0.0); }
  }
  var sum: VoxelSum;
  addVoxelProduct(&sum, vec3f(value, 1.0, 1.0), false);
  addVoxelProduct(&sum, vec3f(origin, 1.0, 1.0), true);
  addVoxelProduct(&sum, vec3f(size, offset, 1.0), true);
  return voxelSumSign(&sum);
}

// First grid plane at or beyond a coordinate, with optional half-cell shift and strict comparison.
// The maximum axis size is 8192, so fourteen bisections suffice including the terminal plane.
fn getVoxelThreshold(value: f32, origin: f32, size: f32, limit: u32,
    shift: f32, strictlyGreater: bool) -> u32 {
  var low = 0u;
  var high = limit;
  for (var iteration = 0u; iteration < 14u; iteration++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let offset = f32(middle) + shift;
    let order = compareVoxelPlane(value, origin, size, offset);
    if (order > 0 || (order == 0 && strictlyGreater)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}

fn minimumVoxelCoordinate(first: f32, second: f32) -> f32 {
  return select(second, first, compareVoxelCoordinates(first, second) < 0);
}

fn maximumVoxelCoordinate(first: f32, second: f32) -> f32 {
  return select(second, first, compareVoxelCoordinates(first, second) > 0);
}

// Sign of orient2d(first, second, origin + size * offset). The determinant is affine in
// the query, so the exact fallback can use the grid's original factors separately.
fn orientVoxelGridProjection(first: vec2f, second: vec2f, origin: vec2f, size: f32, offset: vec2f) -> i32 {
  if (all(abs(first) < vec2f(1.0e10)) && all(abs(second) < vec2f(1.0e10)) &&
      all(abs(origin) < vec2f(1.0e10)) && size < 1.0e10) {
    let displacement = size * offset;
    let a = first - (origin + displacement);
    let b = second - (origin + displacement);
    let positive = a.x * b.y;
    let negative = a.y * b.x;
    let determinant = positive - negative;
    let pointError = 0.000001 * (abs(origin) + abs(displacement));
    let error = 0.000002 * (abs(positive) + abs(negative)) +
      dot(pointError, abs((second - first).yx));
    if (abs(determinant) > max(1.0e-20, error)) {
      return select(-1, 1, determinant > 0.0);
    }
  }
  var sum: VoxelSum;
  addVoxelProduct(&sum, vec3f(first.x, second.y, 1.0), false);
  addVoxelProduct(&sum, vec3f(first.y, second.x, 1.0), true);
  for (var axis = 0u; axis < 2u; axis++) {
    let other = 1u - axis;
    let reverse = axis == 1u;
    addVoxelProduct(&sum, vec3f(origin[axis], first[other], 1.0), reverse);
    addVoxelProduct(&sum, vec3f(origin[axis], second[other], 1.0), !reverse);
    addVoxelProduct(&sum, vec3f(size, offset[axis], first[other]), reverse);
    addVoxelProduct(&sum, vec3f(size, offset[axis], second[other]), !reverse);
  }
  return voxelSumSign(&sum);
}

fn getPointVoxelAxis(value: f32, origin: f32, size: f32, dimension: u32) -> i32 {
  if (compareVoxelPlane(value, origin, size, f32(dimension)) >= 0) { return -1; }
  return i32(getVoxelThreshold(value, origin, size, dimension, 0.0, true)) - 1;
}
`;
