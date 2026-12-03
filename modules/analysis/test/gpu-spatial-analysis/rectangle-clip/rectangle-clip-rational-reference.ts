// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Fraction = {numerator: bigint; denominator: bigint};
type Point = [Fraction, Fraction];

const ZERO = fraction(0n);
const ONE = fraction(1n);

function fraction(numerator: bigint, denominator = 1n): Fraction {
  return denominator < 0n
    ? {numerator: -numerator, denominator: -denominator}
    : {numerator, denominator};
}

function compare(first: Fraction, second: Fraction): bigint {
  return first.numerator * second.denominator - second.numerator * first.denominator;
}

function interpolate(start: Fraction, end: Fraction, parameter: Fraction): Fraction {
  return fraction(
    start.numerator * end.denominator * (parameter.denominator - parameter.numerator) +
      end.numerator * start.denominator * parameter.numerator,
    start.denominator * end.denominator * parameter.denominator
  );
}

function intersect(start: Fraction, end: Fraction, bound: Fraction): Fraction {
  // t = (bound - start) / (end - start), letting the common start denominator cancel.
  return fraction(
    compare(bound, start) * end.denominator,
    compare(end, start) * bound.denominator
  );
}

/** Interprets every packed coordinate as an integer number of 2^-149 units. */
function unpack(coordinate: number): Fraction {
  const word = getFloat32Words([coordinate])[0];
  const exponent = (word >>> 23) & 255;
  if (exponent === 255) throw new RangeError('Rational clipping requires finite coordinates');
  const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  return fraction(
    (word < 0x80000000 ? 1n : -1n) *
      (BigInt(significand) << BigInt(Math.max(0, exponent - 1)))
  );
}

function unpackPoints(coordinates: readonly number[]): (Point | undefined)[] {
  const points: (Point | undefined)[] = [];
  for (let index = 0; index < coordinates.length; index += 2) {
    const horizontal = Math.fround(coordinates[index]);
    const vertical = Math.fround(coordinates[index + 1]);
    points.push(
      Number.isFinite(horizontal) && Number.isFinite(vertical)
        ? [unpack(horizontal), unpack(vertical)]
        : undefined
    );
  }
  return points;
}

/** Divide exact integers and round their quotient to the nearest float32 lattice step. */
function packWord({numerator, denominator}: Fraction): number {
  const sign = numerator < 0n ? 0x80000000 : 0;
  const magnitude = numerator < 0n ? -numerator : numerator;
  let shift = Math.max(0, magnitude.toString(2).length - denominator.toString(2).length - 23);
  if (shift > 0 && magnitude < (denominator << BigInt(shift + 23))) shift--;
  const divisor = denominator << BigInt(shift);
  let significand = magnitude / divisor;
  const twiceRemainder = 2n * (magnitude % divisor);
  if (twiceRemainder > divisor || (twiceRemainder === divisor && (significand & 1n) !== 0n)) {
    significand++;
  }
  if (significand === 0x1000000n) {
    significand >>= 1n;
    shift++;
  }
  if (shift === 0 && significand < 0x800000n) return sign + Number(significand);
  return sign + (shift + 1) * 0x800000 + Number(significand & 0x7fffffn);
}

export function getFloat32Words(coordinates: readonly number[]): number[] {
  return Array.from(new Uint32Array(Float32Array.from(coordinates).buffer));
}

/** Computes one face intersection for the legacy-publication comparison. */
export function getLineFaceCrossingWords(
  start: ArrayLike<number>,
  end: ArrayLike<number>,
  axis: 0 | 1,
  coordinate: number
): number[] {
  const bound = unpack(coordinate);
  const parameter = intersect(unpack(start[axis]), unpack(end[axis]), bound);
  const otherAxis = axis === 0 ? 1 : 0;
  const free = interpolate(unpack(start[otherAxis]), unpack(end[otherAxis]), parameter);
  return (axis === 0 ? [bound, free] : [free, bound]).map(packWord);
}

/** Exact interval clipping followed by a single rounding of each published coordinate. */
export function clipLineRational(coordinates: readonly number[], bounds: readonly number[]) {
  const points = unpackPoints(coordinates);
  const limits = bounds.map(unpack);
  const pieces: Point[][] = [];
  let continuation: Point[] | undefined;
  for (let index = 1; index < points.length; index++) {
    const start = points[index - 1];
    const end = points[index];
    if (!start || !end) {
      continuation = undefined;
      continue;
    }
    let first = ZERO;
    let last = ONE;
    for (const axis of [0, 1] as const) {
      const order = compare(start[axis], end[axis]);
      const lower = limits[axis];
      const upper = limits[axis + 2];
      if (order === 0n) {
        if (compare(start[axis], lower) < 0n || compare(start[axis], upper) > 0n) {
          first = ONE;
          last = ZERO;
          break;
        }
        continue;
      }
      const enter = intersect(start[axis], end[axis], order < 0n ? lower : upper);
      const exit = intersect(start[axis], end[axis], order < 0n ? upper : lower);
      if (compare(enter, first) > 0n) first = enter;
      if (compare(exit, last) < 0n) last = exit;
    }
    if (compare(first, last) >= 0n) {
      continuation = undefined;
      continue;
    }
    const startPoint: Point = [
      interpolate(start[0], end[0], first),
      interpolate(start[1], end[1], first)
    ];
    const endPoint: Point = [
      interpolate(start[0], end[0], last),
      interpolate(start[1], end[1], last)
    ];
    if (continuation && compare(first, ZERO) === 0n) {
      continuation.push(endPoint);
    } else {
      continuation = [startPoint, endPoint];
      pieces.push(continuation);
    }
    if (compare(last, ONE) !== 0n) continuation = undefined;
  }
  return pieces.map(piece => piece.flat().map(packWord));
}

/** Independently clips an implicit-closure ring with rational coordinates between stages. */
export function clipRingRational(coordinates: readonly number[], bounds: readonly number[]) {
  const points = unpackPoints(coordinates);
  let ring = points.filter((point): point is Point => point !== undefined);
  if (ring.length !== points.length) return [];
  const limits = bounds.map(unpack);
  for (const axis of [0, 1] as const) {
    for (const upper of [false, true]) {
      const bound = limits[upper ? axis + 2 : axis];
      const inside = (point: Point) =>
        upper ? compare(point[axis], bound) <= 0n : compare(point[axis], bound) >= 0n;
      const clipped: Point[] = [];
      for (let index = 0; index < ring.length; index++) {
        const start = ring[(index + ring.length - 1) % ring.length];
        const end = ring[index];
        const startInside = inside(start);
        const endInside = inside(end);
        if (startInside !== endInside) {
          const parameter = intersect(start[axis], end[axis], bound);
          const otherAxis = axis === 0 ? 1 : 0;
          const free = interpolate(start[otherAxis], end[otherAxis], parameter);
          clipped.push(axis === 0 ? [bound, free] : [free, bound]);
        }
        if (endInside) clipped.push(end);
      }
      ring = clipped;
    }
  }
  return ring.flat().map(packWord);
}
