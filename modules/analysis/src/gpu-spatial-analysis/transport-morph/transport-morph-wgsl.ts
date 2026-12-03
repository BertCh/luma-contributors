// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE,
  GPU_TRANSPORT_MORPH_MAXIMUM_MASS
} from './transport-morph-parameters';

export const POINT_VALIDITY_WGSL = `${IS_FINITE_VALUE_WGSL}
fn isMorphPosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2<f32>(${getWGSLFloatLiteral(GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE)}));
}
fn isMorphMass(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  let nonnegative = (bits & 0x80000000u) == 0u || (bits & 0x7fffffffu) == 0u;
  return isFiniteValue(value) && nonnegative &&
    value <= ${getWGSLFloatLiteral(GPU_TRANSPORT_MORPH_MAXIMUM_MASS)};
}`;

export const RASTER_INDEX_WGSL = `
fn cellIndexPosition(cell: u32) -> vec2<f32> {
  return vec2<f32>(f32(cell % GRID_WIDTH), f32(cell / GRID_WIDTH));
}`;

// Linked into kernels with the shared raster grid's width and center offset.
export const RASTER_COORDINATES_WGSL = `${RASTER_INDEX_WGSL}
fn worldPosition(cell: u32) -> vec2<f32> {
  let pixel = cellIndexPosition(cell) + vec2<f32>(PIXEL_CENTER);
  let column = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
  let row = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 6u]);
  let origin = vec2<f32>(parameters[parametersOffset + 4u], parameters[parametersOffset + 7u]);
  return origin + column * pixel.x + row * pixel.y;
}
fn cellArea() -> f32 {
  return abs(parameters[parametersOffset + 2u] * parameters[parametersOffset + 6u] -
    parameters[parametersOffset + 3u] * parameters[parametersOffset + 5u]);
}`;

export const MORPH_INTERPOLATION_WGSL = `
fn getMorphPosition(first: vec2<f32>, second: vec2<f32>, time: f32) -> vec2<f32> {
  // Preserve exact endpoint coordinates and suppress any rounding from a subtract/add mix.
  if (time == 0.0) { return first; }
  if (time == 1.0) { return second; }
  return (1.0 - time) * first + time * second;
}`;

export const QUANTILE_MASS_BITS_WGSL = `
fn quantileSignificand(bits: u32) -> u32 {
  let biasedExponent = (bits >> 23u) & 255u;
  return (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
}
fn quantileBitExponent(bits: u32) -> i32 {
  let biasedExponent = (bits >> 23u) & 255u;
  return max(i32(biasedExponent) - 127, -126) - 23;
}`;

export const QUANTILE_MASS_ENCODING_WGSL = `${UINT64_WGSL}
${QUANTILE_MASS_BITS_WGSL}
struct EncodedQuantileMass {
  units: vec2<u32>,
  exact: bool,
}
fn encodeQuantileMass(value: f32, quantumExponent: i32) -> EncodedQuantileMass {
  let bits = bitcast<u32>(value);
  let shift = quantileBitExponent(bits) - quantumExponent;
  let wide = vec2<u32>(0u, quantileSignificand(bits));
  if (shift >= 0) {
    return EncodedQuantileMass(shiftLeftUint64(wide, u32(shift)), true);
  }
  let droppedBits = u32(-shift);
  let units = shiftRightUint64(wide, droppedBits);
  return EncodedQuantileMass(units, all(shiftLeftUint64(units, droppedBits) == wide));
}`;

// The CDF sits on a common exact binary lattice. Storage pairs are [low, high].
export const QUANTILE_EVENTS_WGSL = `${UINT64_WGSL}
${getBinarySearchWGSL('sourceEnds', 'u64')}
${getBinarySearchWGSL('targetEnds', 'u64')}
fn sourceEnd(row: u32) -> vec2<u32> {
  return vec2<u32>(sourceEnds[sourceEndsOffset + 2u * row + 1u], sourceEnds[sourceEndsOffset + 2u * row]);
}
fn targetEnd(row: u32) -> vec2<u32> {
  return vec2<u32>(targetEnds[targetEndsOffset + 2u * row + 1u], targetEnds[targetEndsOffset + 2u * row]);
}
fn sourceStart(row: u32) -> vec2<u32> {
  if (row == 0u) { return vec2<u32>(0u); }
  return sourceEnd(row - 1u);
}
fn targetStart(row: u32) -> vec2<u32> {
  if (row == 0u) { return vec2<u32>(0u); }
  return targetEnd(row - 1u);
}
fn writeQuantilePair(slot: u32, sourceRow: u32, targetRow: u32, start: vec2<u32>) {
  let sourceFinish = sourceEnd(sourceRow);
  let targetFinish = targetEnd(targetRow);
  let finish = select(targetFinish, sourceFinish, isLessUint64(sourceFinish, targetFinish));
  if (isLessUint64(start, finish)) {
    let units = subtractUint64(finish, start);
    let exponent = quantum[quantumOffset];
    // The integer interval is positive. Reject it explicitly if publishing or using it in a
    // float32 reduction could flush it to zero. The largest shift is 23 at exponent -149.
    if (exponent < -126 && isLessUint64(units, vec2<u32>(0u, 1u << u32(-126 - exponent)))) {
      atomicAdd(&invalid[invalidOffset], 1u);
      return;
    }
    let normalExponent = max(exponent, -126);
    let mass = ldexp(ldexp(uint64ToFloat(units), exponent - normalExponent), normalExponent);
    pairMass[pairMassOffset + slot] = mass;
    sourceKeys[sourceKeysOffset + slot] = sourceRow;
    targetKeys[targetKeysOffset + slot] = targetRow;
  }
}
`;

export const WRITE_QUANTILE_EVENTS_WGSL = `
  pairMass[pairMassOffset + index] = 0.0;
  sourceKeys[sourceKeysOffset + index] = 0xffffffffu;
  targetKeys[targetKeysOffset + index] = 0xffffffffu;
  if (quantileChecks[quantileChecksOffset] == 0u) { return; }
  if (index < SOURCE_COUNT) {
    let start = sourceStart(index);
    if (all(start == sourceEnd(index))) { return; }
    let targetRow = upperBoundTargetEnds(0u, TARGET_COUNT, start);
    if (targetRow < TARGET_COUNT) {
      writeQuantilePair(index, index, targetRow, start);
    }
  } else {
    // Target row zero starts at zero and is either empty or tied with the first source event.
    let targetRow = index - SOURCE_COUNT + 1u;
    let start = targetStart(targetRow);
    if (all(start == targetEnd(targetRow))) { return; }
    let sourceRow = upperBoundSourceEnds(0u, SOURCE_COUNT, start);
    if (sourceRow < SOURCE_COUNT && any(sourceStart(sourceRow) != start)) {
      writeQuantilePair(index, sourceRow, targetRow, start);
    }
  }`;

export const DEPOSIT_RASTER_MORPH_WGSL = `
  let pairIndex = index / 4u;
  let corner = index % 4u;
  let mass = pairMass[pairMassOffset + pairIndex];
  depositionKeys[depositionKeysOffset + index] = 0xffffffffu;
  depositionMass[depositionMassOffset + index] = 0.0;
  if (mass == 0.0) { return; }
  let first = cellIndexPosition(sourceKeys[sourceKeysOffset + pairIndex]);
  let second = cellIndexPosition(targetKeys[targetKeysOffset + pairIndex]);
  let last = vec2<f32>(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
  let position = clamp(getMorphPosition(first, second, parameters[parametersOffset]), vec2<f32>(0.0), last);
  let lower = floor(position);
  let fraction = position - lower;
  let usesUpper = vec2<bool>((corner & 1u) != 0u, (corner & 2u) != 0u);
  let pixel = min(vec2<u32>(lower) + select(vec2<u32>(0u), vec2<u32>(1u), usesUpper), vec2<u32>(last));
  let weight = select(vec2<f32>(1.0) - fraction, fraction, usesUpper);
  let contribution = mass * (weight.x * weight.y);
  if (contribution > 0.0) {
    depositionKeys[depositionKeysOffset + index] = pixel.y * GRID_WIDTH + pixel.x;
    depositionMass[depositionMassOffset + index] = contribution;
  }`;
