// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {FIXED_POINT_WORD_COUNT} from '../../analysis-core/kernels/fixed-point-accumulator';
import {FLOAT32_SCALE_DOWN_WGSL} from '../column-classification/float32-scale-down-wgsl';
import {
  COLUMN_COMPONENTS_EXTENT_WORDS,
  COLUMN_COMPONENTS_MOMENT_WORDS
} from './column-components-parameters';

export const COLUMN_COMPONENTS_FINITE_WGSL = IS_FINITE_VALUE_WGSL;

export function getColumnPairWGSL(columnCount: number): string {
  return /* wgsl */ `
const COLUMN_COUNT: u32 = ${columnCount}u;
const PAIR_COUNT: u32 = ${(columnCount * (columnCount + 1)) / 2}u;

fn getColumnPair(pairIndex: u32) -> vec2<u32> {
  var remaining = pairIndex;
  var first = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let width = COLUMN_COUNT - column;
    if (remaining < width) {
      first = column;
      break;
    }
    remaining -= width;
  }
  return vec2<u32>(first, first + remaining);
}
`;
}

export const COLUMN_EXTENT_WGSL = /* wgsl */ `
const EXTENT_WORDS: u32 = ${COLUMN_COMPONENTS_EXTENT_WORDS}u;

fn getEmptyExtent() -> vec4<f32> {
  // Finite reversed bounds are neutral under min/max, including at the float32 endpoints.
  let largest = bitcast<f32>(0x7f7fffffu);
  return vec4<f32>(largest, largest, -largest, -largest);
}

fn mergeColumnExtent(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(min(left.xy, right.xy), max(left.zw, right.zw));
}
`;

export function getReadColumnExtentWGSL(binding: 'extentInput' | 'extents'): string {
  return /* wgsl */ `
fn readColumnExtent(index: u32) -> vec4<f32> {
  let offset = ${binding}Offset + EXTENT_WORDS * index;
  return vec4<f32>(${binding}[offset], ${binding}[offset + 1u],
    ${binding}[offset + 2u], ${binding}[offset + 3u]);
}
`;
}

/** Complete rows share support. Adjacent columns occupy the two lanes of an extent record. */
export const READ_COMPLETE_COLUMN_EXTENT_WGSL = /* wgsl */ `
fn readCompleteColumnExtent(columns: vec2<u32>) -> vec4<f32> {
  let first = extentsOffset + EXTENT_WORDS * (columns.x / 2u) + columns.x % 2u;
  let second = extentsOffset + EXTENT_WORDS * (columns.y / 2u) + columns.y % 2u;
  return vec4<f32>(extents[first], extents[second], extents[first + 2u], extents[second + 2u]);
}
`;

export const WRITE_COLUMN_EXTENT_WGSL = /* wgsl */ `
fn writeColumnExtent(index: u32, extent: vec4<f32>) {
  let offset = extentOutputOffset + EXTENT_WORDS * index;
  extentOutput[offset] = extent.x;
  extentOutput[offset + 1u] = extent.y;
  extentOutput[offset + 2u] = extent.z;
  extentOutput[offset + 3u] = extent.w;
}
`;

export const COLUMN_FRAME_WGSL =
  GET_NAN_WGSL +
  FLOAT32_SCALE_DOWN_WGSL +
  /* wgsl */ `
struct ColumnFrame {
  origin: f32,
  power: i32,
}

fn getColumnPower(magnitude: f32) -> i32 {
  if (magnitude == 0.0) { return 0i; }
  return max(-126i, frexp(magnitude).exp);
}

fn normalizeColumnValue(value: f32, power: i32) -> f32 {
  // For shifts of 127 or 128, ldexp may return zero even for a normal result.
  if (power > 0i) { return scaleDownFloat32(value, u32(power)); }
  return ldexp(value, -power);
}

fn getColumnFrame(low: f32, high: f32) -> ColumnFrame {
  if (low > high) { return ColumnFrame(0.0, 0i); }
  let power = getColumnPower(max(abs(low), abs(high)));
  let lower = normalizeColumnValue(low, power);
  let upper = normalizeColumnValue(high, power);
  // Use a nearby endpoint when all differences are exact by Sterbenz's lemma.
  if (lower > 0.0 && 0.5 * upper <= lower) { return ColumnFrame(lower, power); }
  if (upper < 0.0 && 0.5 * lower >= upper) { return ColumnFrame(upper, power); }
  return ColumnFrame(0.0, power);
}

fn shiftColumnValue(value: f32, frame: ColumnFrame) -> f32 {
  return normalizeColumnValue(value, frame.power) - frame.origin;
}

fn restoreColumnScale(value: f32, power: i32) -> f32 {
  if (value == 0.0) { return value; }
  let parts = frexp(value);
  let exponent = parts.exp + power;
  // Recognize overflow before ldexp. Do not make a nonfinite intermediate and then test it.
  if (exponent > 128i) { return getNaN(); }
  if (exponent < -149i) { return 0.0; }
  return ldexp(parts.fract, exponent);
}
`;

export const COLUMN_MOMENT_WGSL = /* wgsl */ `
const MOMENT_WORDS: u32 = ${COLUMN_COMPONENTS_MOMENT_WORDS}u;

struct ColumnMoment {
  count: f32,
  mean: vec2<f32>,
  // First variance numerator, second variance numerator, cross-product numerator.
  scatter: vec3<f32>,
}

fn mergeColumnMoments(left: ColumnMoment, right: ColumnMoment) -> ColumnMoment {
  if (left.count == 0.0) { return right; }
  if (right.count == 0.0) { return left; }
  let count = left.count + right.count;
  let fraction = right.count / count;
  let difference = right.mean - left.mean;
  // Between-group scatter is n_left*n_right/n times the outer product of the mean difference.
  let between = vec3<f32>(difference.x * difference.x, difference.y * difference.y,
    difference.x * difference.y) * (left.count * fraction);
  return ColumnMoment(count, left.mean + fraction * difference,
    left.scatter + right.scatter + between);
}
`;

/** A moment tile stores all pair records, then optionally one integer total per column. */
export function getColumnMomentTileWordCount(columnCount: number, completeCase: boolean): number {
  const pairCount = (columnCount * (columnCount + 1)) / 2;
  return (
    pairCount * COLUMN_COMPONENTS_MOMENT_WORDS +
    (completeCase ? columnCount * FIXED_POINT_WORD_COUNT : 0)
  );
}

export function getColumnMomentStorageWGSL(columnCount: number, completeCase: boolean): string {
  const pairCount = (columnCount * (columnCount + 1)) / 2;
  return /* wgsl */ `
const MOMENT_PAIR_COUNT: u32 = ${pairCount}u;
const MOMENT_TILE_WORDS: u32 = ${getColumnMomentTileWordCount(columnCount, completeCase)}u;

fn getColumnMomentWord(index: u32) -> u32 {
  return (index / MOMENT_PAIR_COUNT) * MOMENT_TILE_WORDS + (index % MOMENT_PAIR_COUNT) * MOMENT_WORDS;
}
${
  completeCase
    ? /* wgsl */ `
fn getColumnSumWord(tile: u32, column: u32) -> u32 {
  return tile * MOMENT_TILE_WORDS + MOMENT_PAIR_COUNT * MOMENT_WORDS + ${FIXED_POINT_WORD_COUNT}u * column;
}
`
    : ''
}
`;
}

export function getReadColumnMomentWGSL(binding: 'momentInput' | 'moments'): string {
  return /* wgsl */ `
fn readColumnMoment(index: u32) -> ColumnMoment {
  let offset = ${binding}Offset + getColumnMomentWord(index);
  return ColumnMoment(bitcast<f32>(${binding}[offset]),
    vec2<f32>(bitcast<f32>(${binding}[offset + 1u]), bitcast<f32>(${binding}[offset + 2u])),
    vec3<f32>(bitcast<f32>(${binding}[offset + 3u]), bitcast<f32>(${binding}[offset + 4u]),
      bitcast<f32>(${binding}[offset + 5u])));
}
`;
}

export function getReadColumnSumWGSL(binding: 'momentInput' | 'moments'): string {
  return /* wgsl */ `
fn readColumnSum(tile: u32, column: u32) -> vec3<u32> {
  let offset = ${binding}Offset + getColumnSumWord(tile, column);
  return vec3<u32>(${binding}[offset], ${binding}[offset + 1u], ${binding}[offset + 2u]);
}
`;
}

export const WRITE_COLUMN_MOMENT_WGSL = /* wgsl */ `
fn writeColumnMoment(index: u32, moment: ColumnMoment) {
  let offset = momentOutputOffset + getColumnMomentWord(index);
  momentOutput[offset] = bitcast<u32>(moment.count);
  momentOutput[offset + 1u] = bitcast<u32>(moment.mean.x);
  momentOutput[offset + 2u] = bitcast<u32>(moment.mean.y);
  momentOutput[offset + 3u] = bitcast<u32>(moment.scatter.x);
  momentOutput[offset + 4u] = bitcast<u32>(moment.scatter.y);
  momentOutput[offset + 5u] = bitcast<u32>(moment.scatter.z);
}
`;

export const WRITE_COLUMN_SUM_WGSL = /* wgsl */ `
fn writeColumnSum(tile: u32, column: u32, sum: vec3<u32>) {
  let offset = momentOutputOffset + getColumnSumWord(tile, column);
  momentOutput[offset] = sum.x;
  momentOutput[offset + 1u] = sum.y;
  momentOutput[offset + 2u] = sum.z;
}
`;
