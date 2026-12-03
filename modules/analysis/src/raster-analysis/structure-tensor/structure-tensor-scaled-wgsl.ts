// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** @internal Keeps tensor arithmetic in range until a float32 output is actually required. */
export const STRUCTURE_TENSOR_SCALED_WGSL = /* wgsl */ `
struct TensorScaled {
  fraction: f32,
  exponent: i32,
}

// Decode subnormal inputs from their bits as well. The fraction calculation only uses normal
// numbers, and all nonzero results have 0.5 <= abs(fraction) < 1.
fn tensorScaled(value: f32) -> TensorScaled {
  let bits = bitcast<u32>(value);
  let biasedExponent = (bits >> 23u) & 255u;
  let fractionBits = bits & 0x7fffffu;
  if (biasedExponent == 0u) {
    if (fractionBits == 0u) { return TensorScaled(0.0, 0i); }
    let parts = frexp(f32(fractionBits));
    let fraction = select(parts.fract, -parts.fract, (bits >> 31u) != 0u);
    return TensorScaled(fraction, parts.exp - 149i);
  }
  return TensorScaled(bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u),
    i32(biasedExponent) - 126i);
}

fn tensorNegate(value: TensorScaled) -> TensorScaled {
  return TensorScaled(-value.fraction, value.exponent);
}

fn tensorMultiply(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  let result = tensorScaled(first.fraction * second.fraction);
  return TensorScaled(result.fraction, result.exponent + first.exponent + second.exponent);
}

fn tensorAdd(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let exponent = max(first.exponent, second.exponent);
  // A fraction more than 26 bits away cannot affect cancellation or change a normal f32 sum
  // by an ulp. Bound ldexp's arguments independently of the input exponent range.
  let firstShift = first.exponent - exponent;
  let secondShift = second.exponent - exponent;
  if (firstShift < -26i) { return second; }
  if (secondShift < -26i) { return first; }
  let result = tensorScaled(ldexp(first.fraction, firstShift) + ldexp(second.fraction, secondShift));
  return TensorScaled(result.fraction, result.exponent + exponent);
}

fn tensorDivide(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  let result = tensorScaled(first.fraction / second.fraction);
  return TensorScaled(result.fraction, result.exponent + first.exponent - second.exponent);
}

fn tensorFitsFloat32(value: TensorScaled) -> bool {
  return value.fraction == 0.0 || value.exponent <= 128i;
}

// Call only after tensorFitsFloat32. Encode normal values without an intermediate 2^exponent,
// which can be outside float32 range even when the final value is finite.
fn tensorToFloat32(value: TensorScaled) -> f32 {
  if (value.fraction == 0.0 || value.exponent < -149i) { return 0.0; }
  if (value.exponent >= -125i) {
    let signAndFraction = bitcast<u32>(value.fraction) & 0x807fffffu;
    return bitcast<f32>(signAndFraction | (u32(value.exponent + 126i) << 23u));
  }
  return ldexp(value.fraction, value.exponent);
}
`;
