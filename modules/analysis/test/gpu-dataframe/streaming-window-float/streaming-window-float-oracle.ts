// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type FloatWindowRow = readonly [time: bigint, value: number, keep?: boolean];

export type FloatWindowFrame = {
  start: bigint;
  end: bigint;
  resetWord?: number;
  groups: readonly (readonly FloatWindowRow[])[];
};

export function getFloatBits(value: number): number {
  return new Uint32Array(Float32Array.of(value).buffer)[0];
}

function getFloatFromBits(bits: number): number {
  return new Float32Array(Uint32Array.of(bits).buffer)[0];
}

const INFINITY_BITS = 0x7f800000;
const SQUARE_QUANTUM_RECIPROCAL = 2 ** 298;

/** Find the two neighbouring float encodings by value, then compare rational distances exactly. */
function roundToFloatBits(units: bigint): number {
  if (units === 0n) return 0;
  const negative = units < 0n;
  const magnitude = negative ? -units : units;
  const getUnitsAtBits = (bits: number): bigint =>
    BigInt(
      (bits === INFINITY_BITS ? 2 ** 128 : getFloatFromBits(bits)) * SQUARE_QUANTUM_RECIPROCAL
    );
  let lower = 0;
  let upper = INFINITY_BITS;
  while (upper - lower > 1) {
    const middle = Math.floor((lower + upper) / 2);
    if (getUnitsAtBits(middle) <= magnitude) lower = middle;
    else upper = middle;
  }
  const distanceBelow = magnitude - getUnitsAtBits(lower);
  const distanceAbove = getUnitsAtBits(upper) - magnitude;
  const nearest =
    distanceAbove < distanceBelow || (distanceAbove === distanceBelow && lower % 2 === 1)
      ? upper
      : lower;
  return nearest + (negative ? 0x80000000 : 0);
}

function recomputeGroups(
  history: readonly (readonly FloatWindowRow[])[],
  start: bigint,
  end: bigint
) {
  return history.map(rows => {
    const retained = rows.filter(([time]) => time >= start && time <= end);
    // Float64 represents binary32 exactly. Scaling to the smallest binary32 quantum is an
    // exact exponent change that leaves an integer within the float64 exponent range.
    const observations = retained.map(([, value]) => value);
    const units = observations.map(value => BigInt(value * 2 ** 149));
    const sum = units.reduce((total, value) => total + value, 0n);
    const sumOfSquares = units.reduce((total, value) => total + value * value, 0n);
    const earliest = retained.reduce<bigint | undefined>(
      (earliestTime, [time]) =>
        earliestTime === undefined || time < earliestTime ? time : earliestTime,
      undefined
    );
    return {
      retained,
      earliest: earliest ?? 0n,
      count: retained.length,
      sum: roundToFloatBits(sum << 149n),
      sumOfSquares: roundToFloatBits(sumOfSquares),
      minimum: getFloatBits(retained.length ? Math.min(...observations) : 0),
      maximum: getFloatBits(retained.length ? Math.max(...observations) : 0),
      validity: Number(retained.length > 0)
    };
  });
}

/** Keep accepted input history since the last reset and rebuild the requested window from it. */
export function replayFloatWindows(
  frames: readonly FloatWindowFrame[],
  batchRowCapacity: number,
  residentRowCapacity: number
) {
  let history: FloatWindowRow[][] = frames[0].groups.map(() => []);
  let committed: {start: bigint; end: bigint} | undefined;
  return frames.map(({start, end, resetWord = 0, groups}) => {
    const reset = resetWord === 1;
    const validWindow =
      (resetWord === 0 || reset) &&
      start <= end &&
      (reset || (committed !== undefined && start >= committed.start && end >= committed.end));
    let validity = validWindow;
    let candidateOverflow = false;
    let sumOverflow = false;
    let invalidCount = 0;
    if (validWindow) {
      const attemptedHistory = groups.map((rows, groupIndex) => {
        const accepted: FloatWindowRow[] = reset ? [] : history[groupIndex].slice();
        if (rows.length > batchRowCapacity) {
          validity = false;
          return accepted;
        }
        for (const [time, originalValue, keep = true] of rows) {
          if (!keep) continue;
          const value = Math.fround(originalValue);
          if (!Number.isFinite(value)) invalidCount++;
          else if (time > end) validity = false;
          else accepted.push([time, value]);
        }
        return accepted;
      });
      const attemptedGroups = recomputeGroups(attemptedHistory, start, end);
      for (const [index, group] of attemptedGroups.entries()) {
        if (groups[index].length > batchRowCapacity) continue;
        if (group.count > residentRowCapacity) {
          candidateOverflow = true;
        } else if (
          group.sum % 0x80000000 === INFINITY_BITS ||
          group.sumOfSquares === INFINITY_BITS
        ) {
          sumOverflow = true;
        }
      }
      if (validity && !candidateOverflow && !sumOverflow) {
        history = attemptedHistory;
        committed = {start, end};
      }
    }
    return {
      groups: recomputeGroups(history, committed?.start ?? 0n, committed?.end ?? 0n),
      status: {
        complete: Number(validity && !candidateOverflow && !sumOverflow),
        candidateOverflow: Number(candidateOverflow),
        validity: Number(validity),
        sumOverflow: Number(sumOverflow),
        invalidCount
      }
    };
  });
}
