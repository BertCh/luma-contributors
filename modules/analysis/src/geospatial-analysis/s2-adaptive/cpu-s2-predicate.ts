// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  S2_PREDICATE_ERROR_BAND,
  S2_PREDICATE_INVALID,
  S2_PREDICATE_UNCERTAIN,
  validateAdaptiveS2PredicateOptions,
  validateAdaptiveS2SignConvention,
  type AdaptiveS2PredicateKind,
  type AdaptiveS2SignConvention
} from './s2-predicate-parameters';

export type AdaptiveS2PredicateInput = {
  first: Float32Array;
  second: Float32Array;
  third: Float32Array;
  fourth?: Float32Array;
};

export type AdaptiveS2PredicateResult = {
  /** Orientation sign or Boolean interior crossing. Invalid rows have relation 0. */
  relation: Int32Array;
  /** 1 for valid directions (including exact degeneracies), 0 for invalid directions. */
  validity: Uint32Array;
  status: {
    /** Number of valid rows resolved by the CPU fallback, including exact degeneracies. */
    uncertainCount: Uint32Array;
    /** Number of rows with an invalid direction. */
    invalidCount: Uint32Array;
  };
};

type Direction = [number, number, number];

function readDirection(values: Float32Array, offset: number): Direction {
  return [values[offset], values[offset + 1], values[offset + 2]];
}

function isDirection(direction: Direction): boolean {
  return direction.every(value => Math.abs(value) <= 1) && direction.some(value => value !== 0);
}

function getBandSign(first: Direction, second: Direction, third: Direction): number {
  const round = Math.fround;
  const firstTerm = round(
    round(round(first[1] * second[2]) - round(first[2] * second[1])) * third[0]
  );
  const secondTerm = round(
    round(round(first[2] * second[0]) - round(first[0] * second[2])) * third[1]
  );
  const thirdTerm = round(
    round(round(first[0] * second[1]) - round(first[1] * second[0])) * third[2]
  );
  const determinant = round(round(firstTerm + secondTerm) + thirdTerm);
  return Math.abs(determinant) <= S2_PREDICATE_ERROR_BAND
    ? S2_PREDICATE_UNCERTAIN
    : Math.sign(determinant);
}

function getExactSign(first: Direction, second: Direction, third: Direction): number {
  const positiveFirst = first[1] * second[2] * third[0];
  const positiveSecond = first[2] * second[0] * third[1];
  const positiveThird = first[0] * second[1] * third[2];
  const negativeFirst = first[2] * second[1] * third[0];
  const negativeSecond = first[0] * second[2] * third[1];
  const negativeThird = first[1] * second[0] * third[2];
  const determinant =
    positiveFirst -
    negativeFirst +
    (positiveSecond - negativeSecond) +
    (positiveThird - negativeThird);
  const permanent =
    Math.abs(positiveFirst) +
    Math.abs(positiveSecond) +
    Math.abs(positiveThird) +
    Math.abs(negativeFirst) +
    Math.abs(negativeSecond) +
    Math.abs(negativeThird);
  // Products of three binary32 values are in range for binary64 arithmetic, even at 2^-447.
  // 32 epsilons bounds rounding in the products, the five additions, and the bound itself.
  if (Math.abs(determinant) > 32 * Number.EPSILON * permanent) return Math.sign(determinant);

  // Every binary32 value is an integer multiple of 2^-149. Scaling by that exact power
  // of two preserves the determinant sign and allows exact cancellation with BigInt.
  const toInteger = (value: number) => BigInt(value * 2 ** 149);
  const [firstX, firstY, firstZ] = first.map(toInteger);
  const [secondX, secondY, secondZ] = second.map(toInteger);
  const [thirdX, thirdY, thirdZ] = third.map(toInteger);
  const exact =
    (firstY * secondZ - firstZ * secondY) * thirdX +
    (firstZ * secondX - firstX * secondZ) * thirdY +
    (firstX * secondY - firstY * secondX) * thirdZ;
  return exact > 0n ? 1 : exact < 0n ? -1 : 0;
}

function compareDirections(left: Direction, right: Direction): number {
  return left[0] - right[0] || left[1] - right[1] || left[2] - right[2];
}

function getS2Sign(first: Direction, second: Direction, third: Direction): number {
  const exactSign = getExactSign(first, second, third);
  if (exactSign !== 0) return exactSign;

  let [smallest, middle, largest] = [first, second, third];
  let parity = 1;
  if (compareDirections(smallest, middle) > 0) {
    [smallest, middle] = [middle, smallest];
    parity = -parity;
  }
  if (compareDirections(middle, largest) > 0) {
    [middle, largest] = [largest, middle];
    parity = -parity;
  }
  if (compareDirections(smallest, middle) > 0) {
    [smallest, middle] = [middle, smallest];
    parity = -parity;
  }
  if (!compareDirections(smallest, middle) || !compareDirections(middle, largest)) return 0;

  // Expand the determinant using S2's positive infinitesimals in the sorted rows:
  // (x, y, z) exponents (4, 2, 1), (32, 16, 8), (256, 128, 64).
  // Each determinant term uses distinct rows and columns. With the constant
  // coefficient zero, the first nonzero coefficient in increasing exponent
  // order determines the sign. Float32 products are exact in float64 and their
  // differences preserve the sign, including subnormals.
  // After exponent 12, the largest point must be on the z axis. The exponent
  // 20 coefficient then guarantees a sign because that point is nonzero.
  const [smallestX, smallestY] = smallest;
  const [middleX, middleY, middleZ] = middle;
  const [largestX, largestY, largestZ] = largest;
  const leadingSign =
    Math.sign(middleX * largestY - middleY * largestX) || // exponent 1
    Math.sign(middleZ * largestX - middleX * largestZ) || // exponent 2
    Math.sign(middleY * largestZ - middleZ * largestY) || // exponent 4
    Math.sign(smallestY * largestX - smallestX * largestY) || // exponent 8
    Math.sign(largestX) || // exponent 10
    Math.sign(-largestY) || // exponent 12
    Math.sign(smallestX * largestZ) || // exponent 16 (largestX is zero)
    Math.sign(largestZ); // exponent 20
  return parity * leadingSign;
}

function classifyRow(
  input: AdaptiveS2PredicateInput,
  offset: number,
  getSign: typeof getBandSign
): number {
  const first = readDirection(input.first, offset);
  const second = readDirection(input.second, offset);
  const third = readDirection(input.third, offset);
  const fourth = input.fourth && readDirection(input.fourth, offset);
  if (
    !isDirection(first) ||
    !isDirection(second) ||
    !isDirection(third) ||
    (fourth && !isDirection(fourth))
  ) {
    return S2_PREDICATE_INVALID;
  }
  const firstSide = getSign(first, second, third);
  if (!fourth) return firstSide;
  const secondSide = getSign(first, second, fourth);
  const thirdSide = getSign(third, fourth, first);
  const fourthSide = getSign(third, fourth, second);
  // A proper crossing needs two straddles that select the same antipode. The
  // same test applies to perturbed signs. A zero then means duplicate points.
  const sides = [firstSide, -secondSide, -thirdSide, fourthSide];
  if (sides.includes(0) || (sides.includes(1) && sides.includes(-1))) return 0;
  return sides.some(side => Math.abs(side) === S2_PREDICATE_UNCERTAIN) ? S2_PREDICATE_UNCERTAIN : 1;
}

export function classifyAdaptiveS2PredicateRows(
  id: string,
  rowCount: number,
  input: AdaptiveS2PredicateInput,
  band?: Int32Array,
  signConvention: AdaptiveS2SignConvention = 'geometric'
): AdaptiveS2PredicateResult {
  for (const name of ['first', 'second', 'third', 'fourth'] as const) {
    if (name === 'fourth' && input.fourth === undefined) continue;
    validateRequirement(
      id,
      input[name]?.length === 3 * rowCount,
      `${name} must contain ${rowCount} packed xyz rows`
    );
  }
  if (band !== undefined) {
    validateRequirement(id, band.length === rowCount, `band must contain ${rowCount} sint32 rows`);
  }
  const relation = new Int32Array(rowCount);
  const validity = new Uint32Array(rowCount);
  const getRefinedSign = signConvention === 's2-symbolic' ? getS2Sign : getExactSign;
  let uncertainCount = 0;
  let invalidCount = 0;
  for (let row = 0; row < rowCount; row++) {
    const offset = 3 * row;
    let classification = band ? band[row] : classifyRow(input, offset, getBandSign);
    const uncertain = classification === S2_PREDICATE_UNCERTAIN;
    if (uncertain) classification = classifyRow(input, offset, getRefinedSign);
    if (classification === S2_PREDICATE_INVALID) {
      invalidCount++;
      continue;
    }
    uncertainCount += Number(uncertain);
    validity[row] = 1;
    relation[row] = classification;
  }
  return {
    relation,
    validity,
    status: {
      uncertainCount: Uint32Array.of(uncertainCount),
      invalidCount: Uint32Array.of(invalidCount)
    }
  };
}

/**
 * Runs the adaptive predicate on packed float32 directions without a GPU.
 * The geometric default returns zero for coplanar orientations and tests strict
 * minor-arc crossings. The S2 symbolic convention breaks exact ties between distinct
 * input triples and tests crossing in the resulting perturbed geometry, including for
 * distinct antipodal endpoints. Shared vertices and duplicate edge endpoints return zero
 * in both conventions. Equality and lexicographic order use the supplied xyz values.
 *
 * What differs from mixed execution:
 * - CPU float32 emulation can choose a different side of the error band near its cutoff.
 *   The final relation and validity are independent of that choice.
 */
export function computeAdaptiveS2PredicatesOnCPU(
  predicate: AdaptiveS2PredicateKind,
  input: AdaptiveS2PredicateInput,
  signConvention: AdaptiveS2SignConvention = 'geometric'
): AdaptiveS2PredicateResult {
  const id = 'adaptive-s2-predicate';
  const rowCount = input.first.length / 3;
  validateAdaptiveS2PredicateOptions(id, rowCount, predicate, input.fourth !== undefined);
  return classifyAdaptiveS2PredicateRows(
    id,
    rowCount,
    input,
    undefined,
    validateAdaptiveS2SignConvention(id, signConvention)
  );
}
