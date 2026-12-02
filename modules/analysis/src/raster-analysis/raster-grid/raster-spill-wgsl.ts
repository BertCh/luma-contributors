// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

/**
 * Order-preserving `u32` keys of `f32` values and the shared grid helpers of the spill fill WGSL.
 * `getSpillKey(a) < getSpillKey(b)` exactly when `a < b` for finite values (`-0` sorts below `+0`).
 * Defines `SPILL_*` constants for a `width x height` grid and `getSpillNeighbor`, whose first four
 * directions (E, SE, S, SW) visit every unordered neighbor pair once. @internal
 */
export function getSpillCommonWGSL(width: number, height: number): string {
  return /* wgsl */ `
const SPILL_WIDTH: u32 = ${width}u;
const SPILL_HEIGHT: u32 = ${height}u;
const SPILL_NONE: u32 = 0xffffffffu;
const SPILL_BOUNDARY_FLAG: u32 = 0x80000000u;
const SPILL_ID_MASK: u32 = 0x7fffffffu;
const SPILL_INFINITE_KEY: u32 = 0xffffffffu;

fn getSpillNeighbor(cell: u32, direction: u32) -> u32 {
  var columnOffsets = array<i32, 8>(1, 1, 0, -1, -1, -1, 0, 1);
  var rowOffsets = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  let column = i32(cell % SPILL_WIDTH) + columnOffsets[direction];
  let row = i32(cell / SPILL_WIDTH) + rowOffsets[direction];
  if (column < 0 || row < 0 || column >= i32(SPILL_WIDTH) || row >= i32(SPILL_HEIGHT)) {
    return SPILL_NONE;
  }
  return u32(row) * SPILL_WIDTH + u32(column);
}

${IS_FINITE_VALUE_WGSL}
fn getSpillKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, bits >= 0x80000000u);
}

fn getSpillValueBits(key: u32) -> u32 {
  return select(~key, key & 0x7fffffffu, key >= 0x80000000u);
}`;
}
