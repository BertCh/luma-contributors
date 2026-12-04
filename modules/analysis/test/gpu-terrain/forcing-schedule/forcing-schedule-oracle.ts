// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ForcingOracle = {
  timestamps: readonly number[];
  /** One nested array per knot, either one scalar or one value per cell. */
  fields: readonly (readonly number[])[];
  validity?: readonly (readonly number[])[];
  interpolation: 'hold' | 'linear';
  cellCount: number;
};

const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

function isElapsedTime(time: number): boolean {
  return time === 0 || (Number.isFinite(time) && time >= MINIMUM_NORMAL_FLOAT32);
}

/** Forward scan over the uploaded words, followed by binary64 slope interpolation. */
export function sampleForcingOnCPU(schedule: ForcingOracle, time: number) {
  const {fields, validity, interpolation, cellCount} = schedule;
  const timestamps = schedule.timestamps.map(Math.fround);
  const encodedTime = Math.fround(time);
  const elapsedTime = isElapsedTime(encodedTime) ? encodedTime : NaN;
  const linear = interpolation === 'linear';
  const covered =
    timestamps.length > 0 &&
    timestamps.every((knotTime, knot) => {
      if (!isElapsedTime(knotTime)) return false;
      if (knot === 0) return true;
      const previousTime = timestamps[knot - 1];
      return linear
        ? Math.fround(knotTime - previousTime) >= MINIMUM_NORMAL_FLOAT32
        : knotTime > previousTime;
    }) &&
    elapsedTime >= timestamps[0] &&
    elapsedTime <= timestamps[timestamps.length - 1];
  const values = new Array<number>(cellCount).fill(NaN);
  if (covered) {
    const nextKnot = timestamps.findIndex(knotTime => knotTime > elapsedTime);
    const previousKnot = nextKnot === -1 ? timestamps.length - 1 : nextKnot - 1;
    const leftDistance = elapsedTime - timestamps[previousKnot];
    const getValue = (knot: number, cell: number) => {
      const row = fields[knot].length === 1 ? 0 : cell;
      return !validity || validity[knot][row] >>> 0 !== 0 ? Math.fround(fields[knot][row]) : NaN;
    };
    if (!linear || leftDistance === 0) {
      for (let cell = 0; cell < cellCount; cell++) {
        const value = getValue(previousKnot, cell);
        if (Number.isFinite(value)) values[cell] = value;
      }
    } else {
      const interval = timestamps[nextKnot] - timestamps[previousKnot];
      const rightDistance = timestamps[nextKnot] - elapsedTime;
      // Round at the shader's eligibility checks, then evaluate the slope in binary64.
      const distancesSupported = [leftDistance, rightDistance].every(distance => {
        const encodedDistance = Math.fround(distance);
        const encodedWeight = Math.fround(encodedDistance / Math.fround(interval));
        return encodedDistance >= MINIMUM_NORMAL_FLOAT32 && encodedWeight >= MINIMUM_NORMAL_FLOAT32;
      });
      if (distancesSupported) {
        for (let cell = 0; cell < cellCount; cell++) {
          const previous = getValue(previousKnot, cell);
          const next = getValue(nextKnot, cell);
          if (Number.isFinite(previous) && Number.isFinite(next)) {
            const slope = (next - previous) / interval;
            values[cell] = previous + slope * leftDistance;
          }
        }
      }
    }
  }
  const valid = values.map(value => Number(Number.isFinite(value)));
  const invalidCount = valid.filter(flag => flag === 0).length;
  return {values, validity: valid, elapsedTime, invalidCount, complete: Number(invalidCount === 0)};
}

export const RAINFALL_SCHEDULE = {
  timestamps: [0, 1 / 4, 1 / 2],
  fields: [[1 / 64], [3 / 64], [1 / 64]],
  cellCount: 1
} as const;

export const INITIAL_RAIN_COLUMN = {elapsedTime: 0, depth: 1};

/** Closed square meter, wet at rest, no faces with nonzero flux and no infiltration. */
export function stepRainColumnOnCPU(
  schedule: ForcingOracle,
  state: typeof INITIAL_RAIN_COLUMN,
  requestedDuration: number,
  fallbackRainfallRate = 0
) {
  const sampled = sampleForcingOnCPU(schedule, state.elapsedTime);
  // With equal unit spacings, closed boundaries and Courant factor 1, the stable bound is
  // 1 / sqrt(g h ((1 / dx)^2 + (1 / dy)^2)).
  const accepted = requestedDuration <= 1 / Math.sqrt(2 * 9.81 * state.depth);
  const advanced = accepted ? requestedDuration : 0;
  const rate = sampled.values[0];
  const rainfall = Number.isFinite(rate) && rate >= 0 ? rate : fallbackRainfallRate;
  const rainIn = rainfall * advanced;
  return {
    sampled,
    accepted,
    advanced,
    rainIn,
    state: {elapsedTime: state.elapsedTime + advanced, depth: state.depth + rainIn}
  };
}
