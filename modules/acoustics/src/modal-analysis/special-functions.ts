// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Evaluates the ordinary Bessel function J of non-negative integer order and dimensionless x. */
export function computeBesselJ(order: number, x: number): number {
  const magnitude = Math.abs(x);
  if (!Number.isFinite(magnitude)) {
    return NaN;
  }
  if (magnitude * magnitude <= 12 * (order + 1)) {
    return computeBesselSeries(order, x, -1);
  }

  // The symmetric half of the periodic trapezoidal rule, with compensated summation.
  const intervalCount = Math.ceil(48 + magnitude + order);
  const step = Math.PI / intervalCount;
  let sum = order % 2 === 0 ? 1 : 0;
  let correction = 0;
  for (let pointIndex = 1; pointIndex < intervalCount; pointIndex++) {
    const angle = pointIndex * step;
    const value = Math.cos(order * angle - magnitude * Math.sin(angle)) - correction;
    const updatedSum = sum + value;
    correction = updatedSum - sum - value;
    sum = updatedSum;
  }
  return (x < 0 && order % 2 === 1 ? -sum : sum) / intervalCount;
}

/** Evaluates the ordinary Bessel function Y of order 0 or 1 at positive dimensionless x. */
export function computeBesselY(order: 0 | 1, x: number): number {
  if (!(x > 0) || !Number.isFinite(x)) {
    return NaN;
  }
  if (x >= 12) {
    return computeBesselYAsymptotic(order, x);
  }

  // DLMF 10.8.1: the digamma terms at integer arguments reduce to harmonic sums.
  const eulerConstant = 0.5772156649015329;
  const multiplier = -((x / 2) ** 2);
  let term = 1;
  let harmonicSum: number = order;
  let sum = harmonicSum;
  let correction = 0;
  for (let termIndex = 1; ; termIndex++) {
    term *= multiplier / (termIndex * (termIndex + order));
    harmonicSum += 1 / termIndex + 1 / (termIndex + order);
    const weightedTerm = harmonicSum * term;
    if (Math.abs(weightedTerm) <= Number.EPSILON / 2) break;
    const value = weightedTerm - correction;
    const updatedSum = sum + value;
    correction = updatedSum - sum - value;
    sum = updatedSum;
  }
  const logarithmic =
    (2 / Math.PI) * (Math.log(x) - Math.LN2 + eulerConstant) * computeBesselJ(order, x);
  return order === 0
    ? logarithmic - sum / Math.PI
    : logarithmic - 2 / Math.PI / x - ((x / 2) * sum) / Math.PI;
}

function computeBesselYAsymptotic(order: 0 | 1, x: number): number {
  // DLMF 10.17.4: sum the two Hankel expansions up to the least term or roundoff.
  let term = 1;
  let evenSum = 1;
  let oddSum = 0;
  for (let termIndex = 1; ; termIndex++) {
    const factor = (4 * order ** 2 - (2 * termIndex - 1) ** 2) / (8 * termIndex);
    const nextTerm = term * (factor / x);
    if (Math.abs(nextTerm) >= Math.abs(term) || Math.abs(nextTerm) <= Number.EPSILON / 2) break;
    term = nextTerm;
    if (termIndex % 2 === 0) {
      // Each successive pair gains a factor of i².
      term = -term;
      evenSum += term;
    } else {
      oddSum += term;
    }
  }
  // Rotate sin(x) and cos(x) by π/4 without subtracting a small phase from large x.
  const sine = Math.SQRT1_2 * (Math.sin(x) - Math.cos(x));
  const cosine = Math.SQRT1_2 * (Math.cos(x) + Math.sin(x));
  return (
    Math.sqrt(2 / Math.PI / x) *
    (order === 0 ? sine * evenSum + cosine * oddSum : -cosine * evenSum + sine * oddSum)
  );
}

/** Evaluates the modified Bessel function I of non-negative integer order and dimensionless x. */
export function computeModifiedBesselI(order: number, x: number): number {
  // The power series has terms of a single sign, including when I is small.
  return computeBesselSeries(order, x, 1);
}

/** Evaluates dJ/dx for non-negative integer order and dimensionless x. */
export function computeBesselJDerivative(order: number, x: number): number {
  return order === 0
    ? -computeBesselJ(1, x)
    : (computeBesselJ(order - 1, x) - computeBesselJ(order + 1, x)) / 2;
}

/** Evaluates dI/dx for non-negative integer order and dimensionless x. */
export function computeModifiedBesselIDerivative(order: number, x: number): number {
  return order === 0
    ? computeModifiedBesselI(1, x)
    : (computeModifiedBesselI(order - 1, x) + computeModifiedBesselI(order + 1, x)) / 2;
}

/** Returns the first count strictly positive, dimensionless zeros of J in ascending order. */
export function computeBesselJZeros(order: number, count: number): Float64Array {
  // The first positive zero exceeds the order. The upper bound is deliberately loose.
  return findRootsByScanning(
    value => computeBesselJ(order, value),
    Math.max(order, 0.1),
    order + Math.PI * (count + order / 2 + 1),
    0.1,
    count
  );
}

/** Scans the closed interval [start, end] with positive spacing and bisects sign changes.
 * Returns up to maximumCount distinct roots in increasing x, in the units of the scan. */
export function findRootsByScanning(
  evaluate: (x: number) => number,
  start: number,
  end: number,
  step: number,
  maximumCount: number
): Float64Array {
  if (!(step > 0) || !Number.isFinite(step) || !Number.isFinite(start) || !Number.isFinite(end)) {
    throw new RangeError('Root scanning requires finite endpoints and positive finite spacing');
  }
  if (!Number.isSafeInteger(maximumCount) || maximumCount < 0) {
    throw new RangeError('Root scanning requires a non-negative integer maximumCount');
  }

  const roots: number[] = [];
  if (maximumCount === 0 || start > end) {
    return new Float64Array();
  }

  let left = start;
  let leftValue = evaluate(left);
  if (leftValue === 0) {
    roots.push(left);
  }
  for (let intervalIndex = 1; left < end && roots.length < maximumCount; intervalIndex++) {
    const right = Math.min(end, start + intervalIndex * step);
    if (right <= left) {
      throw new RangeError('Root scan spacing is too small to advance the scan');
    }
    const rightValue = evaluate(right);
    if (rightValue === 0) {
      roots.push(right);
    } else if (haveOppositeSigns(leftValue, rightValue)) {
      roots.push(bisectRoot(evaluate, left, right, leftValue));
    }
    left = right;
    leftValue = rightValue;
  }
  return Float64Array.from(roots);
}

function computeBesselSeries(order: number, x: number, sign: number): number {
  const halfArgument = x / 2;
  let term = 1;
  for (let orderIndex = 1; orderIndex <= order; orderIndex++) {
    term *= halfArgument / orderIndex;
  }
  const multiplier = sign * halfArgument * halfArgument;
  let sum = term;
  let correction = 0;
  for (let termIndex = 1; Number.isFinite(sum); termIndex++) {
    term *= multiplier / (termIndex * (order + termIndex));
    if (Math.abs(term) <= (Number.EPSILON * Math.abs(sum)) / 2) {
      return sum;
    }
    const value = term - correction;
    const updatedSum = sum + value;
    correction = updatedSum - sum - value;
    sum = updatedSum;
  }
  return sum;
}

function haveOppositeSigns(first: number, second: number): boolean {
  return (first < 0 && second > 0) || (first > 0 && second < 0);
}

function bisectRoot(
  evaluate: (x: number) => number,
  left: number,
  right: number,
  leftValue: number
): number {
  while (right - left > 1e-13) {
    const middle = left + (right - left) / 2;
    if (middle === left || middle === right) {
      break;
    }
    const middleValue = evaluate(middle);
    if (middleValue === 0) {
      return middle;
    }
    if (haveOppositeSigns(middleValue, leftValue)) {
      right = middle;
    } else {
      left = middle;
      leftValue = middleValue;
    }
  }
  return left + (right - left) / 2;
}
