// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

// These declarations can coexist with the unprefixed uint64 helpers in the caller's shader.
const wideIntegerNames = Array.from(
  UINT64_WGSL.matchAll(/^(?:fn|struct) (\w+)/gm),
  match => match[1]
);
const wideInteger = UINT64_WGSL.replace(
  new RegExp(String.raw`\b(?:${wideIntegerNames.join('|')})\b`, 'g'),
  name => `splatAxis_${name}`
);

/**
 * Adds getSplatAxisDominantComponent(axis, rotationWords, localAxis) to a shader.
 * Pass the shared rotation-matrix column for localAxis and the original finite, nonzero
 * quaternion bitcast to vec4u. Returns the scene component index 0, 1 or 2, resolving
 * near ties with exact quaternion numerators and exact ties toward the lowest index.
 * @internal
 */
export const SPLAT_AXIS_DOMINANT_COMPONENT_WGSL = /* wgsl */ `
${wideInteger}
// The exact fallback compares rotation-column numerators using units of 2^-298,
// the square of the smallest positive float32. A product occupies at most 48 bits
// and starts at bit 507 or below, including the off-diagonal factor of two.
// Eighteen 32-bit limbs hold the signed sum of two numerators with room for carries.
const SPLAT_AXIS_NUMERATOR_WORDS = 18u;

fn addSplatAxisProduct(
  numerator: ptr<function, array<u32, SPLAT_AXIS_NUMERATOR_WORDS>>,
  firstWord: u32, secondWord: u32, doubled: bool, negate: bool
) {
  let magnitudes = vec2u(firstWord, secondWord) & vec2u(0x7fffffffu);
  if (any(magnitudes == vec2u(0u))) { return; }
  let exponents = magnitudes >> vec2u(23u);
  let significands = (magnitudes & vec2u(0x007fffffu)) |
    select(vec2u(0u), vec2u(0x00800000u), exponents != vec2u(0u));
  let alignedExponents = max(exponents, vec2u(1u));
  let shift = alignedExponents.x + alignedExponents.y - 2u + u32(doubled);
  let limb = shift / 32u;
  let bit = shift % 32u;
  let product = splatAxis_multiplyUint32Wide(significands.x, significands.y);
  let lower = splatAxis_shiftLeftUint64(product, bit);
  let upper = splatAxis_shiftRightUint64(product, 64u - bit).y;
  let subtract = (((firstWord ^ secondWord) >> 31u) != 0u) != negate;
  var carry = 0u;
  // Fixed width from the float32 encoding. This loop visits at most 18 limbs.
  for (var index = limb; index < SPLAT_AXIS_NUMERATOR_WORDS; index++) {
    let relative = index - limb;
    var addend = 0u;
    if (relative == 0u) { addend = lower.y; }
    else if (relative == 1u) { addend = lower.x; }
    else if (relative == 2u) { addend = upper; }
    else if (carry == 0u) { break; }
    let previous = (*numerator)[index];
    if (subtract) {
      let partial = previous - addend;
      (*numerator)[index] = partial - carry;
      carry = u32(previous < addend || partial < carry);
    } else {
      let partial = previous + addend;
      let corrected = partial + carry;
      (*numerator)[index] = corrected;
      carry = u32(partial < previous || corrected < partial);
    }
  }
}

fn addSplatAxisNumerator(
  sum: ptr<function, array<u32, SPLAT_AXIS_NUMERATOR_WORDS>>,
  rotation: vec4u, localAxis: u32, component: u32, negate: bool
) {
  // Relabel local axis as the first coordinate of a cyclic permutation.
  let next = (localAxis + 1u) % 3u;
  let last = (localAxis + 2u) % 3u;
  let scalar = rotation.x;
  let along = rotation[localAxis + 1u];
  let across = rotation[next + 1u];
  let remaining = rotation[last + 1u];
  if (component == localAxis) {
    addSplatAxisProduct(sum, scalar, scalar, false, negate);
    addSplatAxisProduct(sum, along, along, false, negate);
    addSplatAxisProduct(sum, across, across, false, !negate);
    addSplatAxisProduct(sum, remaining, remaining, false, !negate);
  } else if (component == next) {
    addSplatAxisProduct(sum, along, across, true, negate);
    addSplatAxisProduct(sum, scalar, remaining, true, negate);
  } else {
    addSplatAxisProduct(sum, along, remaining, true, negate);
    addSplatAxisProduct(sum, scalar, across, true, !negate);
  }
}

fn isSplatAxisComponentLarger(
  axis: vec3f, rotation: vec4u, localAxis: u32, challenger: u32, incumbent: u32
) -> bool {
  let candidate = axis[challenger];
  let current = axis[incumbent];
  let difference = abs(candidate) - abs(current);
  // The float32 column suffices away from rounding ambiguity. Two components
  // below 0.5 cannot win because the maximum of a unit vector is at least 1/sqrt(3).
  if (abs(difference) > 8.0e-6 || max(abs(candidate), abs(current)) < 0.5) {
    return difference > 0.0;
  }
  // In the ambiguous range both candidates have reliable signs. Form the exact
  // difference of absolute numerators. Both share the positive squared norm.
  var numerator: array<u32, SPLAT_AXIS_NUMERATOR_WORDS>;
  addSplatAxisNumerator(&numerator, rotation, localAxis, challenger, candidate < 0.0);
  addSplatAxisNumerator(&numerator, rotation, localAxis, incumbent, current >= 0.0);
  if ((numerator[SPLAT_AXIS_NUMERATOR_WORDS - 1u] >> 31u) != 0u) { return false; }
  for (var index = 0u; index < SPLAT_AXIS_NUMERATOR_WORDS; index++) {
    if (numerator[index] != 0u) { return true; }
  }
  return false;
}

fn getSplatAxisDominantComponent(axis: vec3f, rotation: vec4u, localAxis: u32) -> u32 {
  var dominant = 0u;
  if (isSplatAxisComponentLarger(axis, rotation, localAxis, 1u, dominant)) { dominant = 1u; }
  if (isSplatAxisComponentLarger(axis, rotation, localAxis, 2u, dominant)) { dominant = 2u; }
  return dominant;
}
`;
