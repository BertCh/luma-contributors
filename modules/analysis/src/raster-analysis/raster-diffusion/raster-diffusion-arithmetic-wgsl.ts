// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

// All mantissa arithmetic stays near one. Packing the exponent with integer operations also
// gives a signed, rounded subnormal without relying on ldexp to preserve subnormal results.
export const DIFFUSION_SCALE_WGSL = /* wgsl */ `
struct DiffusionFloatParts { fraction: f32, exponent: i32 }
struct DiffusionArithmeticResult { value: f32, valid: u32 }

fn splitDiffusionFloat(value: f32) -> DiffusionFloatParts {
  let bits = bitcast<u32>(value);
  let sign = bits & 0x80000000u;
  let fraction = bits & 0x7fffffu;
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent != 0u) {
    return DiffusionFloatParts(bitcast<f32>(sign | 0x3f000000u | fraction), i32(exponent) - 126);
  }
  if (fraction == 0u) { return DiffusionFloatParts(value, 0); }
  let leading = firstLeadingBit(fraction);
  let normalized = (fraction << (23u - leading)) & 0x7fffffu;
  return DiffusionFloatParts(bitcast<f32>(sign | 0x3f000000u | normalized), i32(leading) - 148);
}

fn scaleDiffusionFloat(value: f32, power: i32) -> DiffusionArithmeticResult {
  let parts = splitDiffusionFloat(value);
  let bits = bitcast<u32>(parts.fraction);
  let sign = bits & 0x80000000u;
  if ((bits & 0x7fffffffu) == 0u) { return DiffusionArithmeticResult(value, 1u); }
  let exponent = parts.exponent + power;
  if (exponent > 128) { return DiffusionArithmeticResult(0.0, 0u); }
  if (exponent >= -125) {
    return DiffusionArithmeticResult(bitcast<f32>(sign | (u32(exponent + 126) << 23u) | (bits & 0x7fffffu)), 1u);
  }
  if (exponent < -149) { return DiffusionArithmeticResult(bitcast<f32>(sign), 1u); }
  let shift = u32(-125 - exponent);
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let roundingBit = 1u << (shift - 1u);
  let retained = significand >> shift;
  let discarded = significand & ((1u << shift) - 1u);
  let roundUp = discarded > roundingBit || (discarded == roundingBit && (retained & 1u) != 0u);
  return DiffusionArithmeticResult(bitcast<f32>(sign | (retained + u32(roundUp))), 1u);
}
`;

// Report range failure separately so no operation needs to produce a nonfinite value.
export const DIFFUSION_PRODUCT_WGSL = /* wgsl */ `${UINT64_WGSL}
fn multiplyDiffusionFloats(first: f32, second: f32, power: i32) -> DiffusionArithmeticResult {
  let firstParts = splitDiffusionFloat(first);
  let secondParts = splitDiffusionFloat(second);
  let exponent = firstParts.exponent + secondParts.exponent + power;
  if (firstParts.fraction == 0.0 || secondParts.fraction == 0.0) { return DiffusionArithmeticResult(0.0, 1u); }
  if (exponent > 129) { return DiffusionArithmeticResult(0.0, 0u); }
  if (exponent == 129) {
    let firstSignificand = (bitcast<u32>(firstParts.fraction) & 0x7fffffu) | 0x800000u;
    let secondSignificand = (bitcast<u32>(secondParts.fraction) & 0x7fffffu) | 0x800000u;
    // The maximum finite product is (2^24 - 1) shifted left 23 in these units.
    if (compareUint64(multiplyUint32Wide(firstSignificand, secondSignificand),
        vec2u(0x7fffu, 0xff800000u)) > 0) { return DiffusionArithmeticResult(0.0, 0u); }
  }
  return scaleDiffusionFloat(firstParts.fraction * secondParts.fraction, exponent);
}
`;

export const DIFFUSION_ADDITION_WGSL = /* wgsl */ `
fn addDiffusionFloats(first: f32, second: f32) -> DiffusionArithmeticResult {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let larger = max(firstBits & 0x7fffffffu, secondBits & 0x7fffffffu);
  if (((firstBits ^ secondBits) >> 31u) == 0u && larger >= 0x7f000000u) {
    // Both values below 2^127 sum to at most float32 max. Above it, this subtraction is exact.
    let remaining = bitcast<u32>(bitcast<f32>(0x7f7fffffu) - bitcast<f32>(larger)) & 0x7fffffffu;
    if (min(firstBits & 0x7fffffffu, secondBits & 0x7fffffffu) > remaining) {
      return DiffusionArithmeticResult(0.0, 0u);
    }
  }
  return DiffusionArithmeticResult(first + second, 1u);
}

fn getDiffusionWeightedDifference(first: f32, second: f32, weight: f32, power: i32) -> DiffusionArithmeticResult {
  if (first == second) { return DiffusionArithmeticResult(0.0, 1u); }
  let difference = addDiffusionFloats(first, -second);
  if (difference.valid != 0u) { return multiplyDiffusionFloats(weight, difference.value, power); }
  // Opposite-sign large values can overflow before weighting. The weighted operands are safe.
  let weightedFirst = multiplyDiffusionFloats(weight, first, power);
  let weightedSecond = multiplyDiffusionFloats(-weight, second, power);
  return addDiffusionFloats(weightedFirst.value, weightedSecond.value);
}
`;
