// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TrajectoryTimeMode} from '../trajectory-analysis/trajectory-metrics-kernels';

/** Raw timestamp order for closest-approach segment admission and overlap. @internal */
export function getTrajectoryTimestampOrderWGSL(isWordMode: boolean): string {
  return isWordMode
    ? /* wgsl */ `
fn getIntervalTimestampWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}
fn intervalTimestampPrecedes(first: u32, second: u32) -> bool {
  return timeWordsCompare(getIntervalTimestampWords(first), getIntervalTimestampWords(second)) < 0;
}
fn isIntervalTimestampFinite(row: u32) -> bool { return true; }
`
    : /* wgsl */ `
fn getIntervalTimestampKey(row: u32) -> u32 {
  let bits = bitcast<u32>(timestamps[timestampsOffset + row]);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn intervalTimestampPrecedes(first: u32, second: u32) -> bool {
  return getIntervalTimestampKey(first) < getIntervalTimestampKey(second);
}
fn isIntervalTimestampFinite(row: u32) -> bool {
  return (bitcast<u32>(timestamps[timestampsOffset + row]) & 0x7f800000u) != 0x7f800000u;
}
`;
}

/** Timestamp difference as a dyadic, including differences that overflow float32. @internal */
export function getWideTrajectoryTimeWGSL(
  mode: TrajectoryTimeMode,
  wordReader = 'getTimeWords'
): string {
  if (mode === 'words') {
    return /* wgsl */ `
fn isWideTrajectoryTimeFinite(row: u32) -> bool { return true; }
fn getWideTrajectoryTimeDifference(first: u32, second: u32) -> IntervalNumber {
  let left = ${wordReader}(first);
  let right = ${wordReader}(second);
  let forward = timeWordsCompare(left, right) >= 0;
  let words = select(timeWordsSubtract(right, left), timeWordsSubtract(left, right), forward);
  let negative = select(1u, 0u, forward);
  return addIntervalNumbers(getIntervalInteger(words.x, 0, negative), getIntervalInteger(words.y, 32, negative));
}
`;
  }
  return /* wgsl */ `
fn isWideTrajectoryTimeFinite(row: u32) -> bool {
  return isTrajectoryIntervalFinite(timestamps[timestampsOffset + row])${
    mode === 'double-single'
      ? ' && isTrajectoryIntervalFinite(timestampsLow[timestampsLowOffset + row])'
      : ''
  };
}
fn getWideTrajectoryTimeDifference(first: u32, second: u32) -> IntervalNumber {
  let high = subtractIntervalNumbers(getIntervalNumber(timestamps[timestampsOffset + first], 0),
    getIntervalNumber(timestamps[timestampsOffset + second], 0));
  ${
    mode === 'double-single'
      ? `let low = subtractIntervalNumbers(getIntervalNumber(timestampsLow[timestampsLowOffset + first], 0),
    getIntervalNumber(timestampsLow[timestampsLowOffset + second], 0));
  return addIntervalNumbers(high, low);`
      : 'return high;'
  }
}
`;
}

/** Relative position numerators on the actual overlap, with one common positive denominator. @internal */
export const TRAJECTORY_OVERLAP_POSITION_WGSL = /* wgsl */ `
fn getOverlapPositionNumerator(row: u32, boundary: u32) -> IntervalPoint {
  // End weights are measured directly between timestamp rows. Do not form 1 - fraction
  // or subtract two rebased offsets to obtain the shorter remaining time.
  let remaining = getWideTrajectoryTimeDifference(row + 1u, boundary);
  let elapsed = getWideTrajectoryTimeDifference(boundary, row);
  return addIntervalPoints(scaleIntervalPoint(getIntervalPoint(getPosition(row)), remaining),
    scaleIntervalPoint(getIntervalPoint(getPosition(row + 1u)), elapsed));
}
fn getOverlapSeparation(
  low: u32, high: u32, boundary: u32, lowSpan: IntervalNumber, highSpan: IntervalNumber
) -> IntervalPoint {
  return subtractIntervalPoints(scaleIntervalPoint(getOverlapPositionNumerator(high, boundary), lowSpan),
    scaleIntervalPoint(getOverlapPositionNumerator(low, boundary), highSpan));
}
`;
