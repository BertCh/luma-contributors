// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Stable-history design using exact date words until time has been reduced to one period. */
export function getBFASTStableDesignWGSL(
  ticksPerYear: number,
  includeTrend: boolean,
  hasHarmonics: boolean
): string {
  return `${
    includeTrend
      ? `fn bfastElapsedTicks(slice: u32, firstSlice: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(slice), rasterAxisWords(firstSlice));
}`
      : ''
  }
${
    hasHarmonics
      ? `${UINT64_WGSL}
fn bfastSeasonalTurns(date: vec2<u32>, origin: vec2<u32>, period: f32) -> f32 {
  let periodTicks = period * ${getWGSLFloatLiteral(Math.fround(ticksPerYear))};
  let periodBits = bitcast<u32>(periodTicks);
  let exponent = i32((periodBits >> 23u) & 255u);
  let significand = (periodBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0i);
  let exponentShift = max(-149i, exponent - 150i);
  // Above this power of two the unsigned Int64 distance is less than one period. Use years
  // directly, including when the period in ticks overflows f32.
  if (exponentShift >= 64i) {
    return (timeWordsDifferenceToF32(date, origin) * RASTER_AXIS_YEARS_PER_TICK) / period;
  }
  if (significand == 0u) { return missing(); }

  let forward = timeWordsCompare(date, origin) >= 0i;
  let magnitude = select(timeWordsSubtract(origin, date), timeWordsSubtract(date, origin), forward).yx;
  // periodTicks = significand * 2^exponentShift. For positive shifts, split off the low
  // bits first. For negative shifts, extend the remainder by zero bits modulo the significand.
  let integerShift = u32(max(0i, exponentShift));
  let whole = shiftRightUint64(magnitude, integerShift);
  var remainder = whole.y % significand;
  if (whole.x != 0u) { remainder = divideUint64ByUint32(whole, significand).remainder; }
  for (var remaining = -exponentShift; remaining > 0i; remaining -= 8i) {
    // The remainder is at most 24 bits, so appending up to eight bits stays in u32.
    remainder = (remainder << u32(min(8i, remaining))) % significand;
  }
  let lowBits = subtractUint64(magnitude, shiftLeftUint64(whole, integerShift));
  let fraction = ldexp(uint64ToFloat(lowBits), -i32(integerShift));
  let turns = (f32(remainder) + fraction) / f32(significand);
  return select(-turns, turns, forward);
}
fn bfastSeasonalBasis(turns: f32, harmonic: u32) -> vec2<f32> {
  let angle = 6.283185307179586 * f32(harmonic) * turns;
  return vec2<f32>(cos(angle), sin(angle));
}`
      : ''
  }
fn bfastStableDesignColumn(column: u32, trend: f32, turns: f32) -> f32 {
  if (column == 0u) { return 1.0; }
  ${includeTrend ? 'if (column == 1u) { return trend; }' : ''}
  ${
    hasHarmonics
      ? `let harmonicColumn = column + ${includeTrend ? 0 : 1}u;
  let basis = bfastSeasonalBasis(turns, harmonicColumn / 2u);
  return basis[harmonicColumn % 2u];`
      : 'return 0.0;'
  }
}`;
}
