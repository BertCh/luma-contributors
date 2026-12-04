// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ClosestApproachTrack} from './closest-approach-oracle';

type Vector = readonly [bigint, bigint];
type TimeEncoding = 'float32' | 'words';
type Interval = {enter: bigint; exit: bigint; closest: bigint; minimum: number};
const FLOAT32_UNIT = 1n << 149n;
// More than the 240 fractional bits needed by the narrowest supplied chord.
const FRACTION_BITS = 384n;
const FRACTION_UNIT = 1n << FRACTION_BITS;
const TIME_UNIT = FLOAT32_UNIT * FRACTION_UNIT;

function getFloat32Units(value: number): bigint {
  const bits = new Uint32Array(Float32Array.of(value).buffer)[0];
  const exponent = (bits >>> 23) & 255;
  const significand = (bits & 0x7fffff) | (exponent ? 0x800000 : 0);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 ? -magnitude : magnitude;
}

function getRatio(numerator: bigint, denominator: bigint): number {
  if (numerator < 0n) return -getRatio(-numerator, denominator);
  const numeratorShift = Math.max(0, numerator.toString(2).length - 54);
  const denominatorShift = Math.max(0, denominator.toString(2).length - 54);
  return (
    (Number(numerator >> BigInt(numeratorShift)) /
      Number(denominator >> BigInt(denominatorShift))) *
    2 ** (numeratorShift - denominatorShift)
  );
}

function roundTimeToFloat32(ticks: bigint): number {
  if (ticks < 0n) return -roundTimeToFloat32(-ticks);
  // Keep 24 significant bits, or the fixed spacing of subnormals, before using Number.
  const discarded = BigInt(Math.max(Number(FRACTION_BITS), ticks.toString(2).length - 24));
  let significand = ticks >> discarded;
  const remainder = ticks - (significand << discarded);
  const midpoint = 1n << (discarded - 1n);
  if (remainder > midpoint || (remainder === midpoint && (significand & 1n) !== 0n)) {
    significand += 1n;
  }
  // The significand and power of two are exact in binary64. fround handles overflow.
  return Math.fround(Number(significand) * 2 ** (Number(discarded - FRACTION_BITS) - 149));
}

function sqrtInteger(value: bigint): bigint {
  if (value < 2n) return value;
  let estimate = 1n << BigInt(Math.ceil(value.toString(2).length / 2));
  for (;;) {
    const next = (estimate + value / estimate) / 2n;
    if (next >= estimate) return estimate;
    estimate = next;
  }
}

function getTrackUnits(track: ClosestApproachTrack, encoding: TimeEncoding) {
  return {
    positions: track.positions.map(
      ([horizontal, vertical]): Vector => [getFloat32Units(horizontal), getFloat32Units(vertical)]
    ),
    times: track.times.map(time =>
      encoding === 'words' ? BigInt(time) * FLOAT32_UNIT : getFloat32Units(time)
    )
  };
}

function subtract(first: Vector, second: Vector): Vector {
  return [first[0] - second[0], first[1] - second[1]];
}

function dot(first: Vector, second: Vector): bigint {
  return first[0] * second[0] + first[1] * second[1];
}

function minimum(first: bigint, second: bigint): bigint {
  return first < second ? first : second;
}

function maximum(first: bigint, second: bigint): bigint {
  return first > second ? first : second;
}

function solveQuadratic(
  start: Vector,
  end: Vector,
  radius: bigint,
  denominator: bigint
): Interval | null {
  const step = subtract(end, start);
  const quadratic = dot(step, step);
  const linear = dot(start, step);
  const offset = dot(start, start) - (radius * denominator) ** 2n;
  if (quadratic === 0n && offset > 0n) return null;
  const discriminant = linear * linear - quadratic * offset;
  if (discriminant < 0n) return null;
  let enter = 0n;
  let exit = FRACTION_UNIT;
  let closest = 0n;
  let nearest = start;
  let nearestDenominator = 1n;
  if (quadratic > 0n) {
    const centre = -linear * FRACTION_UNIT;
    const root = sqrtInteger(discriminant << (2n * FRACTION_BITS));
    const first = centre - root;
    const last = centre + root;
    if (last < 0n || first > quadratic * FRACTION_UNIT) return null;
    enter = maximum(0n, first / quadratic);
    exit = minimum(FRACTION_UNIT, last / quadratic);
    const projection = minimum(maximum(-linear, 0n), quadratic);
    closest = (projection * FRACTION_UNIT) / quadratic;
    nearest = [
      start[0] * quadratic + step[0] * projection,
      start[1] * quadratic + step[1] * projection
    ];
    nearestDenominator = quadratic;
  }
  const scale = denominator * FLOAT32_UNIT * nearestDenominator;
  return {
    enter,
    exit,
    closest,
    minimum: Math.hypot(getRatio(nearest[0], scale), getRatio(nearest[1], scale))
  };
}

/** Independent clock and root oracle. Interpolation and the discriminant use exact BigInt products. */
export function getExtremeEncounterOracle(
  tracks: readonly [ClosestApproachTrack, ClosestApproachTrack],
  radius: number,
  encoding: TimeEncoding,
  publication: 'float64' | 'float32' = 'float64'
) {
  const low = getTrackUnits(tracks[0], encoding);
  const high = getTrackUnits(tracks[1], encoding);
  const origin = low.times[0];
  let first: bigint | undefined;
  let closest = 0n;
  let duration = 0n;
  let distance = Infinity;
  for (let lowRow = 0; lowRow + 1 < low.times.length; lowRow++) {
    const lowSpan = low.times[lowRow + 1] - low.times[lowRow];
    for (let highRow = 0; highRow + 1 < high.times.length; highRow++) {
      const highSpan = high.times[highRow + 1] - high.times[highRow];
      const start = maximum(low.times[lowRow], high.times[highRow]);
      const end = minimum(low.times[lowRow + 1], high.times[highRow + 1]);
      if (lowSpan <= 0n || highSpan <= 0n || end < start) continue;
      // Interpolate from slope and elapsed time in exact integers, sharing the two segment
      // denominators. Formula uses the start fix plus elapsed times displacement.
      const lowStart = low.positions[lowRow];
      const highStart = high.positions[highRow];
      const lowStep = subtract(low.positions[lowRow + 1], lowStart);
      const highStep = subtract(high.positions[highRow + 1], highStart);
      const denominator = lowSpan * highSpan;
      const relativeCoordinate = (axis: 0 | 1, time: bigint) =>
        (highStart[axis] - lowStart[axis]) * denominator +
        highStep[axis] * (time - high.times[highRow]) * lowSpan -
        lowStep[axis] * (time - low.times[lowRow]) * highSpan;
      const interval = solveQuadratic(
        [relativeCoordinate(0, start), relativeCoordinate(1, start)],
        [relativeCoordinate(0, end), relativeCoordinate(1, end)],
        getFloat32Units(radius),
        denominator
      );
      if (!interval) continue;
      const localOrigin = (start - origin) * FRACTION_UNIT;
      const span = end - start;
      const entry = localOrigin + span * interval.enter;
      const hitClosest = localOrigin + span * interval.closest;
      first = first === undefined ? entry : minimum(first, entry);
      duration += span * (interval.exit - interval.enter);
      if (interval.minimum < distance || (interval.minimum === distance && hitClosest < closest)) {
        distance = interval.minimum;
        closest = hitClosest;
      }
    }
  }
  if (first === undefined) return null;
  const publishTime =
    publication === 'float32' ? roundTimeToFloat32 : (time: bigint) => getRatio(time, TIME_UNIT);
  return {
    firstTime: publishTime(first),
    closestTime: publishTime(closest),
    minimumDistance: distance,
    duration: publishTime(duration)
  };
}

/** Recursion at one focal sample. Exact endpoint membership distinguishes visits from residence. */
export function getExtremeRecursionOracle(track: ClosestApproachTrack, radius: number, row = 0) {
  const {positions, times} = getTrackUnits(track, 'float32');
  const centre = positions[row];
  const radialUnits = getFloat32Units(radius);
  let visits = 0;
  let residence = 0n;
  let passage = (times[times.length - 1] - times[row]) * FRACTION_UNIT;
  let censored = 1;
  for (let segment = 0; segment + 1 < times.length; segment++) {
    const start = subtract(positions[segment], centre);
    const end = subtract(positions[segment + 1], centre);
    const interval = solveQuadratic(start, end, radialUnits, 1n);
    if (!interval) continue;
    const span = times[segment + 1] - times[segment];
    if (segment === 0 || dot(start, start) > radialUnits * radialUnits) visits++;
    residence += span * (interval.exit - interval.enter);
    if (segment >= row && censored && dot(end, end) > radialUnits * radialUnits) {
      passage = (times[segment] - times[row]) * FRACTION_UNIT + span * interval.exit;
      censored = 0;
    }
  }
  return {
    revisits: Math.max(0, visits - 1),
    residence: getRatio(residence, TIME_UNIT),
    passage: getRatio(passage, TIME_UNIT),
    censored
  };
}
