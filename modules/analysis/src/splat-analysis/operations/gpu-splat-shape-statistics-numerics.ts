// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Decode positive float32 words without passing subnormal operands through float arithmetic. @internal */
export const SPLAT_SHAPE_SCALE_WORDS_WGSL = /* wgsl */ `
fn getSplatShapeWordParts(word: u32) -> vec2u {
  let exponent = (word >> 23u) & 0xffu;
  let significand = (word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  // In units of 2^-149 the value is significand * 2^shift.
  return vec2u(significand, max(exponent, 1u) - 1u);
}

fn getSplatShapeGapRatio(upperWord: u32, lowerWord: u32, divisorWord: u32) -> f32 {
  let upper = getSplatShapeWordParts(upperWord);
  let divisor = getSplatShapeWordParts(divisorWord);
  // Validated scales have a positive divisor significand in [1, 2^24 - 1].
  if (lowerWord == 0u) {
    return ldexp(f32(upper.x) / f32(divisor.x), i32(upper.y) - i32(divisor.y));
  }
  let lower = getSplatShapeWordParts(lowerWord);
  let exponentGap = upper.y - lower.y;
  if (exponentGap <= 1u) {
    // Align before subtracting so nearby scales have an exact integer gap.
    let gap = (upper.x << exponentGap) - lower.x;
    return ldexp(f32(gap) / f32(divisor.x), i32(lower.y) - i32(divisor.y));
  }
  // At this separation the lower value is less than half the upper value.
  let gap = f32(upper.x) - ldexp(f32(lower.x), -i32(exponentGap));
  return ldexp(gap / f32(divisor.x), i32(upper.y) - i32(divisor.y));
}`;

// This fixed width is derived from three finite float32 operands, not the scene size.
const SPLAT_SHAPE_EXACT_SUM_WORDS = 27;

/** Exact signed product sums for uncertain shape threshold and viewpoint tests. @internal */
export const SPLAT_SHAPE_EXACT_SUM_WGSL =
  SPLAT_SHAPE_SCALE_WORDS_WGSL +
  UINT64_WGSL +
  /* wgsl */ `
// Units are (2^-149)^3. Each term uses at most 3*253 shifts, 72 product bits,
// and one bit for doubling. Sixteen terms and their sign fit in 27 words.
const SPLAT_SHAPE_EXACT_SUM_WORDS = ${SPLAT_SHAPE_EXACT_SUM_WORDS}u;
const SPLAT_SHAPE_ONE_WORD = 0x3f800000u;

fn addSplatShapeProduct(
  sum: ptr<function, array<u32, SPLAT_SHAPE_EXACT_SUM_WORDS>>,
  operands: vec3u, doubled: bool, negate: bool
) {
  if (any((operands & vec3u(0x7fffffffu)) == vec3u(0u))) { return; }
  let first = getSplatShapeWordParts(operands.x);
  let second = getSplatShapeWordParts(operands.y);
  let third = getSplatShapeWordParts(operands.z);
  let pair = multiplyUint32Wide(first.x, second.x);
  let lowProduct = multiplyUint32Wide(pair.y, third.x);
  let highProduct = addUint64(multiplyUint32Wide(pair.x, third.x), vec2u(0u, lowProduct.x));
  let shift = first.y + second.y + third.y + u32(doubled);
  let firstWord = shift / 32u;
  let offset = shift % 32u;
  let low = shiftLeftUint64(vec2u(highProduct.y, lowProduct.y), offset);
  let high = shiftLeftUint64(vec2u(0u, highProduct.x), offset) |
    shiftRightUint64(vec2u(highProduct.y, lowProduct.y), 64u - offset);
  let product = vec4u(low.y, low.x, high.y, high.x);

  let negative = u32((((operands.x ^ operands.y ^ operands.z) >> 31u) != 0u) != negate);
  let signMask = 0u - negative;
  var carry = negative;
  for (var word = firstWord; word < SPLAT_SHAPE_EXACT_SUM_WORDS; word++) {
    let relative = word - firstWord;
    if (relative >= 4u && carry == negative) { break; }
    let addend = select(0u, product[min(relative, 3u)], relative < 4u) ^ signMask;
    let previous = (*sum)[word];
    let partial = previous + addend;
    let total = partial + carry;
    carry = u32(partial < previous || total < partial);
    (*sum)[word] = total;
  }
}

fn isSplatShapeSumNegative(sum: ptr<function, array<u32, SPLAT_SHAPE_EXACT_SUM_WORDS>>) -> bool {
  return ((*sum)[SPLAT_SHAPE_EXACT_SUM_WORDS - 1u] >> 31u) != 0u;
}
`;

/**
 * Strict tests of ratios evaluated against thresholds directly from the uploaded words.
 * Append this block once per module. Call isSplatNeedle with positive, sorted scale words
 * and the packed threshold in [0, 1]. Equality does not flag the row.
 * @internal
 */
export const SPLAT_SHAPE_FLAG_WGSL =
  SPLAT_SHAPE_EXACT_SUM_WGSL +
  /* wgsl */ `
fn isSplatShapeGapBelow(upper: u32, lower: u32, largest: u32, threshold: u32) -> bool {
  if (threshold == 0u) { return false; }
  let rounded = bitcast<u32>(getSplatShapeGapRatio(upper, lower, largest));
  let wordDistance = max(rounded, threshold) - min(rounded, threshold);
  // A gap, division and binary scale change move a normal quotient by fewer than
  // eight float32 steps. A flushed subnormal quotient is likewise below 2^-125.
  if (threshold >= 0x01000000u && wordDistance > 8u) { return rounded < threshold; }
  var sum: array<u32, SPLAT_SHAPE_EXACT_SUM_WORDS>;
  addSplatShapeProduct(&sum, vec3u(upper, SPLAT_SHAPE_ONE_WORD, SPLAT_SHAPE_ONE_WORD), false, false);
  addSplatShapeProduct(&sum, vec3u(lower, SPLAT_SHAPE_ONE_WORD, SPLAT_SHAPE_ONE_WORD), false, true);
  addSplatShapeProduct(&sum, vec3u(threshold, largest, SPLAT_SHAPE_ONE_WORD), false, true);
  return isSplatShapeSumNegative(&sum);
}

fn isSplatNeedle(middle: u32, largest: u32, threshold: f32) -> bool {
  return isSplatShapeGapBelow(middle, 0u, largest, bitcast<u32>(threshold) & 0x7fffffffu);
}`;

/**
 * Scene-space facing predicates for the shared shortest axis, using original float32 words.
 * Use isSplatShapeFacingAway with the unflipped scene-space normal, or call
 * isSplatShapeExactlyFacingAway directly when the fast-path sign is uncertain.
 * Append this block once per module. If both predicate blocks are needed, emit
 * SPLAT_SHAPE_EXACT_SUM_WGSL only once.
 * @internal
 */
export const SPLAT_SHAPE_FACING_WGSL =
  SPLAT_SHAPE_EXACT_SUM_WGSL +
  /* wgsl */ `
fn addSplatShapeAxisProjection(
  sum: ptr<function, array<u32, SPLAT_SHAPE_EXACT_SUM_WORDS>>,
  rotation: vec4u, point: vec3u, axis: u32
) {
  let next = (axis + 1u) % 3u;
  let last = (axis + 2u) % 3u;
  let scalar = rotation.x;
  let along = rotation[axis + 1u];
  let across = rotation[next + 1u];
  let remaining = rotation[last + 1u];
  // The unnormalized rotation column has a positive common denominator.
  addSplatShapeProduct(sum, vec3u(scalar, scalar, point[axis]), false, false);
  addSplatShapeProduct(sum, vec3u(along, along, point[axis]), false, false);
  addSplatShapeProduct(sum, vec3u(across, across, point[axis]), false, true);
  addSplatShapeProduct(sum, vec3u(remaining, remaining, point[axis]), false, true);
  addSplatShapeProduct(sum, vec3u(along, across, point[next]), true, false);
  addSplatShapeProduct(sum, vec3u(scalar, remaining, point[next]), true, false);
  addSplatShapeProduct(sum, vec3u(along, remaining, point[last]), true, false);
  addSplatShapeProduct(sum, vec3u(scalar, across, point[last]), true, true);
}

fn isSplatShapeExactlyFacingAway(scale: vec3f, rotation: vec4f,
    position: vec3f, viewpoint: vec3f) -> bool {
  let scaleWords = bitcast<vec3u>(scale);
  // Match the shared shortest-axis rule, including x, then y, then z for ties.
  let axis = select(select(2u, 1u, scaleWords.y <= scaleWords.z), 0u,
    scaleWords.x <= scaleWords.y && scaleWords.x <= scaleWords.z);
  let rotationWords = bitcast<vec4u>(rotation);
  var sum: array<u32, SPLAT_SHAPE_EXACT_SUM_WORDS>;
  addSplatShapeAxisProjection(&sum, rotationWords, bitcast<vec3u>(viewpoint), axis);
  addSplatShapeAxisProjection(&sum, rotationWords, bitcast<vec3u>(position) ^ vec3u(0x80000000u), axis);
  // An exact zero leaves the axis sign unchanged.
  return isSplatShapeSumNegative(&sum);
}

fn isSplatShapeFacingAway(normal: vec3f, scale: vec3f, rotation: vec4f,
    position: vec3f, viewpoint: vec3f) -> bool {
  let extent = max(abs(viewpoint), abs(position));
  let maximum = max(max(extent.x, extent.y), extent.z);
  let factor: f32 = select(1.0, 0.125, maximum > 0x1p+124f);
  let scaledMaximum = maximum * factor;
  let facing = dot(normal, viewpoint * factor - position * factor);
  // Each scaled displacement is at most 2*scaledMaximum. Allow 2^-18 absolute
  // error per rotation component and additional room for coordinate and dot rounding.
  if (scaledMaximum >= 0x1p-90f && abs(facing) > scaledMaximum * 0x1p-14f) {
    return facing < 0.0;
  }
  return isSplatShapeExactlyFacingAway(scale, rotation, position, viewpoint);
}`;
