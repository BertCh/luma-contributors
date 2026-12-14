// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MINIMUM_NORMAL = 2 ** -1022;
const FLOAT64_FRACTION_BITS = 52;
const FLOAT64_HIDDEN_BIT = 1n << 52n;
const FLOAT64_UNITS_PER_ONE = 1n << 1074n;
const float64Bits = new DataView(new ArrayBuffer(8));

export function getExtent(values: ArrayLike<number>): readonly [number, number] {
  let minimum = Infinity;
  let maximum = -Infinity;
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
  }
  return [minimum, maximum];
}

export function getSortedValues(values: ArrayLike<number>) {
  const sorted: number[] = [];
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (Number.isFinite(value)) sorted.push(value);
  }
  return sorted.sort((left, right) => left - right);
}

/** Interpolate an equal-interval boundary from its integer index and interval count. */
export function getEqualIntervalBoundary(
  lower: number,
  upper: number,
  index: number,
  count: number
) {
  if (index === 0 || lower === upper) return lower;
  if (index === count) return upper;
  const numerator =
    getFloat64Units(lower) * BigInt(count - index) + getFloat64Units(upper) * BigInt(index);
  return divideFloat64Units(numerator, BigInt(count));
}

/** Recognize an exact zero crossing for callers that still pass a rounded interval fraction. */
function isRoundedZeroBoundary(lowerUnits: bigint, spanUnits: bigint, fraction: number) {
  const numerator = lowerUnits < 0n ? -lowerUnits : lowerUnits;
  const denominator = spanUnits < 0n ? -spanUnits : spanUnits;
  let divisor = denominator;
  let remainder = numerator;
  while (remainder !== 0n) {
    const nextRemainder = divisor % remainder;
    divisor = remainder;
    remainder = nextRemainder;
  }
  const count = denominator / divisor;
  // Distinct fractions with denominators through 2^26 are farther apart than
  // one binary64 rounding interval within [0, 1].
  return count <= 1n << 26n && fraction === Number(numerator / divisor) / Number(count);
}

export function interpolate(lower: number, upper: number, fraction: number) {
  if (fraction === 0 || lower === upper) return lower;
  if (fraction === 1) return upper;
  const span = upper - lower;
  const interpolated = lower + span * fraction;
  if ((lower < 0 && upper > 0) || (lower > 0 && upper < 0)) {
    // Adding the endpoints first preserves the midpoint residual, even for subnormals.
    if (fraction === 0.5) return (lower + upper) / 2;
    const lowerMagnitude = Math.abs(lower);
    const upperMagnitude = Math.abs(upper);
    const largest = Math.max(lowerMagnitude, upperMagnitude);
    const smallest = Math.min(lowerMagnitude, upperMagnitude);
    // A finite span and its largest operand are within a factor of two, so this
    // subtraction detects any bits lost in the span, including overflow.
    if (Math.abs(span) - largest !== smallest) {
      const lowerUnits = getFloat64Units(lower);
      const spanUnits = getFloat64Units(upper) - lowerUnits;
      if (interpolated === 0 && isRoundedZeroBoundary(lowerUnits, spanUnits, fraction)) return 0;
      return divideFloat64Units(
        lowerUnits * FLOAT64_UNITS_PER_ONE + spanUnits * getFloat64Units(fraction),
        FLOAT64_UNITS_PER_ONE
      );
    }
  }
  return interpolated;
}

export function getQuantile(sorted: number[], fraction: number) {
  if (!sorted.length) return NaN;
  const position = (sorted.length - 1) * fraction;
  const lower = Math.floor(position);
  return interpolate(sorted[lower], sorted[Math.ceil(position)], position - lower);
}

export function getMomentScale(minimum: number, maximum: number) {
  const magnitude = Math.max(Math.abs(minimum), Math.abs(maximum)) || 1;
  return 2 ** Math.min(1023, Math.floor(Math.log2(magnitude)));
}

export function getFraction(value: number, minimum: number, maximum: number) {
  const span = maximum - minimum;
  if (span === 0) return 0.5;
  return Number.isFinite(span)
    ? (value - minimum) / span
    : (value / 2 - minimum / 2) / (maximum / 2 - minimum / 2);
}

/** Neumaier summation retains small contributions across cancellation. */
export function createSum() {
  let sum = 0;
  let correction = 0;
  return {
    add(value: number) {
      const next = sum + value;
      correction += Math.abs(sum) >= Math.abs(value) ? sum - next + value : value - next + sum;
      sum = next;
    },
    value: () => sum + correction
  };
}

/** Express a finite binary64 value as an exact integer multiple of Number.MIN_VALUE. */
export function getFloat64Units(value: number): bigint {
  float64Bits.setFloat64(0, value);
  const bits = float64Bits.getBigUint64(0);
  const exponent = (bits >> 52n) & 0x7ffn;
  const fraction = bits & (FLOAT64_HIDDEN_BIT - 1n);
  const magnitude = exponent === 0n ? fraction : (FLOAT64_HIDDEN_BIT | fraction) << (exponent - 1n);
  return bits >> 63n ? -magnitude : magnitude;
}

/** Divide units of Number.MIN_VALUE and round once to binary64, including subnormals. */
export function divideFloat64Units(numerator: bigint, denominator: bigint): number {
  if (numerator === 0n) return 0;
  const magnitude = numerator < 0n ? -numerator : numerator;
  // Bit lengths bound the quotient's leading bit to one of two adjacent positions.
  const order = magnitude.toString(2).length - denominator.toString(2).length;
  let shift = Math.max(0, order - FLOAT64_FRACTION_BITS);
  if (shift > 0 && magnitude < denominator << BigInt(order)) shift--;
  const divisor = denominator << BigInt(shift);
  const quotient = magnitude / divisor;
  const twiceRemainder = (magnitude % divisor) * 2n;
  const rounded =
    twiceRemainder > divisor || (twiceRemainder === divisor && quotient % 2n !== 0n)
      ? quotient + 1n
      : quotient;
  const value = Number(rounded) * 2 ** (shift - 1074);
  return numerator < 0n ? -value : value;
}

/** Use powers of two to keep squared deviations in range. Subtract a nearby origin
 * before averaging tight clusters, whose true mean may fall between adjacent doubles. */
export function getMoments(values: ArrayLike<number>) {
  const [min, max] = getExtent(values);
  const scale = getMomentScale(min, max);
  const origin = (max - min < scale ? min : 0) / scale;
  const sum = createSum();
  let count = 0;
  let needsExactMean = false;
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (!Number.isFinite(value)) continue;
    const scaled = value / scale;
    needsExactMean ||= value !== 0 && Math.abs(scaled) < MINIMUM_NORMAL;
    sum.add(scaled - origin);
    count++;
  }
  const total = sum.value();
  const offset = total / count;
  let mean = (origin + offset) * scale;
  // Extreme cancellation can make terms lost in the scaled sum visible in the final mean.
  if (needsExactMean || (total !== 0 && Math.abs(offset) < MINIMUM_NORMAL)) {
    let units = 0n;
    for (let index = 0; index < values.length; index++) {
      const value = values[index];
      if (Number.isFinite(value)) units += getFloat64Units(value);
    }
    mean = divideFloat64Units(units, BigInt(count));
  }
  const center = (value: number) => value / scale - origin - offset;
  const squares = createSum();
  for (let index = 0; index < values.length; index++) {
    if (Number.isFinite(values[index])) squares.add(center(values[index]) ** 2);
  }
  const deviation = Math.sqrt(squares.value() / count);
  return {
    count,
    min: count ? min : NaN,
    max: count ? max : NaN,
    mean: Math.min(max, Math.max(min, mean)),
    standardDeviation: deviation * scale,
    origin,
    offset,
    scale,
    center,
    deviation,
    sumSquares: squares.value()
  };
}
