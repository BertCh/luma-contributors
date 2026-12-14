// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUDataFrameQueryParameters} from '@luma.gl/graph/gpu-dataframe';
import {getThresholdIntervals, type ThresholdRange} from './threshold';

export type MapRangeSettings = ThresholdRange & {
  /** Omit to ignore the second column, including missing entries. Use {} to require finite values. */
  secondary?: ThresholdRange;
  /** Named controls for a prebound source-aligned SQL predicate. */
  parameters?: GPUDataFrameQueryParameters;
};

type Bounds = readonly [number, number, number, number];

const SIGN = 0x80000000;
const MAXIMUM_WORD = 0xffffffff;
const WORD_BASE = 2 ** 32;
// No finite double has an ordered high word of 1. Missing values use (0, 0).
const EMPTY: Bounds = [1, 0, 1, 0];

/**
 * Map a finite IEEE-754 value to a pair of unsigned words ordered lexicographically.
 * This preserves JS comparisons near decimal thresholds and millisecond time brushes.
 * Both signs of zero get the same key. Negative values reverse magnitude order.
 */
function writeKey(scratch: DataView, value: number) {
  scratch.setFloat64(0, value === 0 ? 0 : value);
  const upper = scratch.getUint32(0);
  scratch.setUint32(0, upper & SIGN ? ~upper : upper ^ SIGN);
  if (upper & SIGN) scratch.setUint32(4, ~scratch.getUint32(4));
}

export function packMapRangeValues(values: ArrayLike<number>) {
  const scratch = new DataView(new ArrayBuffer(8));
  const upper = new Uint32Array(values.length);
  const lower = new Uint32Array(values.length);
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    writeKey(scratch, value);
    upper[index] = scratch.getUint32(0);
    lower[index] = scratch.getUint32(4);
  }
  return {upper, lower};
}

// Each of at most three intervals needs at most three crossfilter rectangles.
export const MAXIMUM_MAP_RANGE_RECTANGLES = 9;

/** Encode exact double intervals, including the float32 equality exceptions. */
export function mapRangeBounds(settings: ThresholdRange): readonly Bounds[] {
  const {minimum = -Number.MAX_VALUE, maximum = Number.MAX_VALUE} = settings;
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum) || minimum > maximum)
    throw new Error('Expected ordered finite range bounds.');
  const scratch = new DataView(new ArrayBuffer(8));
  const rectangles: Bounds[] = [];
  for (const interval of getThresholdIntervals(settings)) {
    writeKey(scratch, interval.minimum);
    const start = scratch.getBigUint64(0) + (interval.excludeMinimum ? 1n : 0n);
    writeKey(scratch, interval.maximum);
    const end = scratch.getBigUint64(0) - (interval.excludeMaximum ? 1n : 0n);
    if (start > end) continue;
    const first = Number(start >> 32n);
    const last = Number(end >> 32n);
    const bottom = Number(start % BigInt(WORD_BASE));
    const top = Number(end % BigInt(WORD_BASE));
    if (first === last) {
      rectangles.push([first, bottom, first, top]);
    } else {
      rectangles.push([first, bottom, first, MAXIMUM_WORD]);
      if (first + 1 < last) rectangles.push([first + 1, 0, last - 1, MAXIMUM_WORD]);
      rectangles.push([last, 0, last, top]);
    }
  }
  while (rectangles.length < MAXIMUM_MAP_RANGE_RECTANGLES) rectangles.push(EMPTY);
  return rectangles;
}
