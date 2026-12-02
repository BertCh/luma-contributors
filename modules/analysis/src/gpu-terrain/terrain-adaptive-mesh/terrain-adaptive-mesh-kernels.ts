// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS} from './terrain-adaptive-mesh-parameters';

/**
 * Each axis is a sum of three dyadic products. Store it in units of the smallest product's
 * binary exponent and round the final sum to float32, ties to even. The axis coefficients
 * are binary64, and the sample positions are integer multiples of one half.
 */
export const TERRAIN_MESH_PROJECTION_WGSL = /* wgsl */ `
${UINT64_WGSL}
// Covers the range from a subnormal binary64 coefficient times 0.5 to three terms
// of magnitude 1e30 times 1024.5, including a sign bit.
const AFFINE_ACCUMULATOR_WORDS: u32 = 38u;

struct AffineProduct {
  digits: vec3u,
  power: i32,
  negative: bool,
}

fn getAffineProduct(coefficient: vec2u, twicePosition: u32) -> AffineProduct {
  let exponent = (coefficient.y >> 20u) & 0x7ffu;
  let highSignificand = (coefficient.y & 0xfffffu) | select(0u, 0x100000u, exponent > 0u);
  let lower = multiplyUint32Wide(coefficient.x, twicePosition);
  let upper = multiplyUint32Wide(highSignificand, twicePosition);
  let middle = lower.x + upper.y;
  let high = upper.x + u32(middle < lower.x);
  return AffineProduct(vec3u(lower.y, middle, high), i32(max(exponent, 1u)) - 1076,
    (coefficient.y >> 31u) != 0u);
}

fn accumulateAffineProduct(
  sum: ptr<function, array<u32, AFFINE_ACCUMULATOR_WORDS>>,
  product: AffineProduct,
  minimumPower: i32,
  wordCount: u32
) {
  let shift = u32(product.power - minimumPower);
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  let lower = product.digits << vec3u(bit);
  let upper = select(vec3u(0u), product.digits >> vec3u((32u - bit) % 32u), bit > 0u);
  let words = vec4u(lower.x, lower.y | upper.x, lower.z | upper.y, upper.z);
  let signMask = select(0u, 0xffffffffu, product.negative);
  var carry = u32(product.negative);
  // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
  for (var slot = firstWord; slot < wordCount; slot++) {
    let relative = slot - firstWord;
    if (relative >= 4u && carry == u32(product.negative)) { break; }
    let digit = select(0u, words[min(relative, 3u)], relative < 4u) ^ signMask;
    let previous = (*sum)[slot];
    let partial = previous + digit;
    let total = partial + carry;
    carry = u32(partial < previous || total < partial);
    (*sum)[slot] = total;
  }
}

fn projectTerrainAxis(column: vec2u, row: vec2u, origin: vec2u, twicePosition: vec2u) -> u32 {
  var terms = array<AffineProduct, 3>(
    getAffineProduct(column, twicePosition.x), getAffineProduct(row, twicePosition.y),
    getAffineProduct(origin, 2u));
  var minimumPower = 127;
  var maximumPower = -1076;
  for (var term = 0u; term < 3u; term++) {
    if (all(terms[term].digits == vec3u(0u))) { continue; }
    minimumPower = min(minimumPower, terms[term].power);
    maximumPower = max(maximumPower, terms[term].power);
  }
  if (minimumPower > maximumPower) { return 0u; }
  // Products use at most 65 bits. The sum of three needs at most 67, plus the sign.
  let wordCount = u32(maximumPower - minimumPower + 67) / 32u + 1u;
  var sum: array<u32, AFFINE_ACCUMULATOR_WORDS>;
  for (var term = 0u; term < 3u; term++) {
    if (all(terms[term].digits == vec3u(0u))) { continue; }
    accumulateAffineProduct(&sum, terms[term], minimumPower, wordCount);
  }
  let sign = sum[wordCount - 1u] & 0x80000000u;
  var carry = u32(sign != 0u);
  var leading = -1;
  // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
  for (var slot = 0u; slot < wordCount; slot++) {
    let magnitude = (sum[slot] ^ select(0u, 0xffffffffu, sign != 0u)) + carry;
    carry = u32(carry != 0u && magnitude == 0u);
    sum[slot] = magnitude;
    if (magnitude != 0u) { leading = i32(32u * slot + firstLeadingBit(magnitude)); }
  }
  if (leading < 0) { return 0u; }
  let shift = max(max(0, leading - 23), -149 - minimumPower);
  if (shift > leading + 1) { return sign; }
  let slot = u32(shift) / 32u;
  let bit = u32(shift) % 32u;
  var rounded = sum[slot] >> bit;
  if (bit != 0u && slot + 1u < wordCount) {
    rounded |= sum[slot + 1u] << (32u - bit);
  }
  if (shift > 0) {
    let roundSlot = u32(shift - 1) / 32u;
    let roundMask = 1u << (u32(shift - 1) % 32u);
    var sticky = (sum[roundSlot] & (roundMask - 1u)) != 0u;
    // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
    for (var lowerSlot = 0u; lowerSlot < roundSlot && !sticky; lowerSlot++) {
      sticky = sum[lowerSlot] != 0u;
    }
    rounded += u32((sum[roundSlot] & roundMask) != 0u && (sticky || (rounded & 1u) != 0u));
  }
  let exponent = leading + minimumPower;
  if (exponent < -126) { return sign | rounded; }
  // The implicit bit supplies one exponent unit, and a rounding carry supplies the next.
  return sign | ((u32(exponent + 126) << 23u) + rounded);
}
`;

/** Heap rows two and three are the roots. From the leading bit down, each bit selects a child. */
export const TERRAIN_MESH_TRIANGLE_WGSL = /* wgsl */ `
override GRID_WIDTH: u32;
struct TerrainTriangle {
  first: vec2u,
  second: vec2u,
  apex: vec2u,
}
fn getTriangle(node: u32) -> TerrainTriangle {
  let edge = GRID_WIDTH - 1u;
  var branch = i32(firstLeadingBit(node)) - 1;
  let upper = ((node >> u32(branch)) & 1u) != 0u;
  var first = select(vec2u(0u), vec2u(edge), upper);
  var second = select(vec2u(edge), vec2u(0u), upper);
  var apex = select(vec2u(0u, edge), vec2u(edge, 0u), upper);
  // At most 20 bits (the fixed grid-size limit), independent of the number of samples.
  // contract-allow: single-invocation at most TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS = 20 child bits.
  for (var depth = 0u; depth < ${TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS}u; depth += 1u) {
    if (branch == 0) { break; }
    branch -= 1;
    let midpoint = (first + second) / 2u;
    let right = ((node >> u32(branch)) & 1u) != 0u;
    let previousFirst = first;
    first = select(apex, second, right);
    second = select(previousFirst, apex, right);
    apex = midpoint;
  }
  return TerrainTriangle(first, second, apex);
}
fn getSampleRow(point: vec2u) -> u32 {
  return point.y * GRID_WIDTH + point.x;
}
`;

/**
 * Elevated samples and errors are read as binary32 bit patterns. Compute in integers so no
 * reassociation, overflow in floating expressions, or subnormal flush can underestimate error.
 * Align the three 24-bit significands to the greatest exponent with five guard bits. Each lost
 * tail contributes less than one unit before weighting. Round the positive result upward when
 * re-encoding it. The alignment is exact for nearby exponents and for samples with small integer
 * significands. Infinity in the error map means always split, even at maximum finite tolerance.
 */
export const TERRAIN_MESH_ERROR_WGSL = /* wgsl */ `
struct AlignedSample {
  magnitude: u32,
  discarded: u32,
}
fn getSampleExponent(bits: u32) -> u32 {
  return max(1u, (bits >> 23u) & 255u);
}
fn alignSample(bits: u32, exponent: u32) -> AlignedSample {
  let implicitBit = select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
  let significand = ((bits & 0x7fffffu) | implicitBit) << 5u;
  let shift = min(31u, exponent - getSampleExponent(bits));
  let magnitude = significand >> shift;
  return AlignedSample(magnitude, u32((magnitude << shift) != significand));
}
fn signedSample(bits: u32, magnitude: u32) -> i32 {
  return select(i32(magnitude), -i32(magnitude), (bits & 0x80000000u) != 0u);
}
fn encodeUpperBound(magnitude: u32, unitPower: i32) -> u32 {
  if (magnitude == 0u) { return 0u; }
  let shift = u32(max(0, max(i32(firstLeadingBit(magnitude)) - 23, -149 - unitPower)));
  let lower = magnitude >> shift;
  let rounded = lower + u32((lower << shift) != magnitude);
  let leading = i32(firstLeadingBit(rounded));
  let exponent = leading + unitPower + i32(shift);
  if (exponent > 127) { return 0x7f800000u; }
  if (exponent < -126) { return rounded << u32(unitPower + i32(shift) + 149); }
  let significand = (rounded << u32(max(0, 23 - leading))) >> u32(max(0, leading - 23));
  return (u32(exponent + 127) << 23u) | (significand & 0x7fffffu);
}
fn getMidpointError(first: u32, second: u32, midpoint: u32) -> u32 {
  let exponent = max(getSampleExponent(first), max(getSampleExponent(second), getSampleExponent(midpoint)));
  let firstAligned = alignSample(first, exponent);
  let secondAligned = alignSample(second, exponent);
  let midpointAligned = alignSample(midpoint, exponent);
  let residual = 2 * signedSample(midpoint, midpointAligned.magnitude) -
    signedSample(first, firstAligned.magnitude) - signedSample(second, secondAligned.magnitude);
  let uncertainty = 2u * midpointAligned.discarded + firstAligned.discarded + secondAligned.discarded;
  // Accounting for the guard bits and division by two gives this unit power.
  return encodeUpperBound(u32(abs(residual)) + uncertainty, i32(exponent) - 156);
}
fn addErrorBounds(first: u32, second: u32) -> u32 {
  if (first == 0u || second == 0u || max(first, second) == 0x7f800000u) {
    return max(first, second);
  }
  let exponent = getSampleExponent(max(first, second));
  let firstAligned = alignSample(first, exponent);
  let secondAligned = alignSample(second, exponent);
  return encodeUpperBound(firstAligned.magnitude + secondAligned.magnitude +
    firstAligned.discarded + secondAligned.discarded, i32(exponent) - 155);
}
`;
