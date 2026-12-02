// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

// Fifteen radix-2^32 digits in units of 2^-224. A finite f32 depth times the smallest supported
// f32 area needs at most 212 fractional bits. The initial and stored terms total less than 2^219 in
// absolute value. Exports need more count bits, since they include every step. At most
// 2^29 exports are below 2^195 each, so their sum is below 2^224. Each
// separate digit sum fits in the shared 96-bit accumulator.
const MATERIAL_DIGITS = 15;
export const EROSION_MATERIAL_BIN_WORDS = 3 * MATERIAL_DIGITS * FIXED_POINT_WORD_COUNT;

export const EROSION_ACCUMULATE_MATERIAL_WGSL =
  UINT64_WGSL +
  FIXED_POINT_WGSL +
  getFixedPointAtomicAddWGSL('materialBins') +
  /* wgsl */ `
const MATERIAL_DIGITS: u32 = ${MATERIAL_DIGITS}u;
const MATERIAL_FRACTION_BITS: u32 = 224u;
const INITIAL_MATERIAL: u32 = 0u;
const STORED_MATERIAL: u32 = 1u;
const EXPORTED_MATERIAL: u32 = 2u;

fn getMaterialSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

fn getMaterialExponent(bits: u32) -> i32 {
  return i32(max((bits >> 23u) & 255u, 1u)) - 150;
}

fn addMaterialDigit(ledgerIndex: u32, digitIndex: u32, digit: u32, negative: bool) {
  if (digit == 0u) { return; }
  let magnitude = vec3u(digit, 0u, 0u);
  addFixedPointToMaterialBins(ledgerIndex * MATERIAL_DIGITS + digitIndex,
    select(magnitude, negateFixedPoint(magnitude), negative));
}

// Both operands are finite float32 values. Multiplication of their significands takes place in
// integers, even when the scaled term itself is outside float32's range.
fn accumulateMaterialProduct(ledgerIndex: u32, depth: f32, area: f32) {
  let depthBits = bitcast<u32>(depth);
  let areaBits = bitcast<u32>(area);
  let depthSignificand = getMaterialSignificand(depthBits);
  if (depthSignificand == 0u) { return; }
  let product = multiplyUint32Wide(depthSignificand, getMaterialSignificand(areaBits));
  let shift = u32(i32(MATERIAL_FRACTION_BITS) + getMaterialExponent(depthBits) + getMaterialExponent(areaBits));
  let digitIndex = shift / 32u;
  let within = shift % 32u;
  let negative = (depthBits >> 31u) != 0u;
  addMaterialDigit(ledgerIndex, digitIndex, product.y << within, negative);
  addMaterialDigit(ledgerIndex, digitIndex + 1u,
    (product.x << within) | ((product.y >> 1u) >> (31u - within)), negative);
  addMaterialDigit(ledgerIndex, digitIndex + 2u, (product.x >> 1u) >> (31u - within), negative);
}
`;

export const EROSION_FINALIZE_MATERIAL_WGSL =
  FIXED_POINT_WGSL +
  /* wgsl */ `
const MATERIAL_DIGITS: u32 = ${MATERIAL_DIGITS}u;
const MATERIAL_FRACTION_BITS: u32 = 224u;
alias Material = array<u32, MATERIAL_DIGITS>;

fn readMaterial(ledgerIndex: u32) -> Material {
  var value: Material;
  var carry = vec3u(0u);
  for (var digit = 0u; digit < MATERIAL_DIGITS; digit++) {
    let offset = materialBinsOffset + 3u * (ledgerIndex * MATERIAL_DIGITS + digit);
    let bin = vec3u(materialBins[offset], materialBins[offset + 1u], materialBins[offset + 2u]);
    let sum = addFixedPoint(bin, carry);
    value[digit] = sum.x;
    carry = vec3u(sum.y, sum.z, select(0u, 0xffffffffu, (sum.z >> 31u) != 0u));
  }
  return value;
}

fn combineMaterial(first: Material, second: Material, subtract: bool) -> Material {
  var result: Material;
  var carry = u32(subtract);
  let xorMask = select(0u, 0xffffffffu, subtract);
  for (var digit = 0u; digit < MATERIAL_DIGITS; digit++) {
    let partial = first[digit] + (second[digit] ^ xorMask);
    let total = partial + carry;
    carry = u32(partial < first[digit] || total < partial);
    result[digit] = total;
  }
  return result;
}

fn getMaterialBit(value: Material, position: u32) -> u32 {
  return (value[position / 32u] >> (position % 32u)) & 1u;
}

// Round only when writing the float outputs. Exact closure and tolerance use the integer ledger.
fn getMaterialFloatBits(value: Material, sign: u32, roundUp: bool) -> u32 {
  var upperWord = 0u;
  for (var digit = 0u; digit < MATERIAL_DIGITS; digit++) {
    if (value[digit] != 0u) { upperWord = digit; }
  }
  let upper = value[upperWord];
  if (upper == 0u) { return 0u; }
  let leading = 32u * upperWord + firstLeadingBit(upper);
  if (leading >= MATERIAL_FRACTION_BITS + 128u) { return sign | 0x7f800000u; }
  // The smallest subnormal float is 2^-149, or bit 75 of this encoding.
  var shift = max(leading, 98u) - 23u;
  let word = shift / 32u;
  let within = shift % 32u;
  var significand = (value[word] >> within) | ((value[word + 1u] << 1u) << (31u - within));
  let roundBit = getMaterialBit(value, shift - 1u) != 0u;
  let stickyPosition = shift - 1u;
  var sticky = (value[stickyPosition / 32u] & ((1u << (stickyPosition % 32u)) - 1u)) != 0u;
  for (var digit = 0u; digit < MATERIAL_DIGITS; digit++) {
    sticky = sticky || (digit < stickyPosition / 32u && value[digit] != 0u);
  }
  let increment = select(roundBit && (sticky || (significand & 1u) != 0u), roundBit || sticky, roundUp);
  significand += u32(increment);
  if (significand == 0x1000000u) {
    significand >>= 1u;
    shift += 1u;
  }
  if (significand < 0x800000u) { return sign | significand; }
  let exponent = shift + 150u - MATERIAL_FRACTION_BITS;
  if (exponent >= 255u) { return sign | 0x7f800000u; }
  return sign | (exponent << 23u) | (significand & 0x7fffffu);
}

fn encodeMaterial(value: Material) -> u32 {
  let sign = value[MATERIAL_DIGITS - 1u] & 0x80000000u;
  if (sign != 0u) {
    var zero: Material;
    return getMaterialFloatBits(combineMaterial(zero, value, true), sign, false);
  }
  return getMaterialFloatBits(value, 0u, false);
}
`;

export const EROSION_PUBLISH_MATERIAL_BODY = /* wgsl */ `
  let initial = readMaterial(0u);
  let stored = readMaterial(1u);
  let exported = readMaterial(2u);
  let closure = combineMaterial(combineMaterial(stored, initial, true), exported, false);
  let negativeClosure = (closure[MATERIAL_DIGITS - 1u] >> 31u) != 0u;
  var magnitude = closure;
  if (negativeClosure) {
    var zero: Material;
    magnitude = combineMaterial(zero, closure, true);
  }
  let initialBits = encodeMaterial(initial);
  let storedBits = encodeMaterial(stored);
  let exportedBits = encodeMaterial(exported);
  let residualBits = getMaterialFloatBits(magnitude, select(0u, 0x80000000u, negativeClosure), false);
  initialMaterial[initialMaterialOffset] = bitcast<f32>(initialBits);
  storedMaterial[storedMaterialOffset] = bitcast<f32>(storedBits);
  outflow[outflowOffset] = bitcast<f32>(exportedBits);
  residual[residualOffset] = bitcast<f32>(residualBits);
  let finiteLedger = all((vec4u(initialBits, storedBits, exportedBits, residualBits) &
    vec4u(0x7fffffffu)) < vec4u(0x7f800000u));
  let usable = control[controlOffset] == 0u && finiteLedger;
  // Compare the upward-rounded absolute value's integer encoding to the packed float32 tolerance.
  // This comparison is exact against any nonnegative f32 and cannot round a violation down.
  let toleranceBits = bitcast<u32>(getMassTolerance()) & 0x7fffffffu;
  let exceedsTolerance = getMaterialFloatBits(magnitude, 0u, true) > toleranceBits;
  control[controlOffset] = select(1u, 0u, usable);
  control[controlOffset + 2u] = u32(usable && exceedsTolerance);
`;
