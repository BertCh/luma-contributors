// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_MAXIMUM_ALPHA,
  GPU_SPLAT_TRANSMITTANCE_FLOOR
} from '../../../src/splat-analysis/operations/splat-limits';
import type {SplatReferenceRay} from './splat-ray-reference';

type Vector3 = readonly [number, number, number];
type IntegerVector = readonly [bigint, bigint, bigint];
type IntegerAxes = readonly [IntegerVector, IntegerVector, IntegerVector];
type CellRange = readonly [number, number];
type SplatBoundaryRow = {
  position: Vector3;
  scales: Vector3;
  rotation: readonly [number, number, number, number];
};

const FLOAT_WORDS = new DataView(new ArrayBuffer(8));
const FRACTION_MASK = (1n << 52n) - 1n;

/**
 * Encode finite float64 inputs as integers in a common power-of-two unit. Each encoded value
 * divided by `one` is exactly the original input. Sharing a unit makes polynomial signs exact.
 */
function encodeIntegers(values: readonly number[]): {integers: bigint[]; one: bigint} {
  const binaryTerms = values.map(value => {
    FLOAT_WORDS.setFloat64(0, value);
    const word = FLOAT_WORDS.getBigUint64(0);
    const exponent = Number((word >> 52n) & 0x7ffn);
    const fraction = word & FRACTION_MASK;
    const significand = exponent === 0 ? fraction : fraction | (1n << 52n);
    return {
      significand: word >> 63n === 0n ? significand : -significand,
      exponent: significand === 0n ? 0 : Math.max(exponent, 1) - 1075
    };
  });
  const commonExponent = Math.min(0, ...binaryTerms.map(term => term.exponent));
  return {
    integers: binaryTerms.map(
      ({significand, exponent}) => significand << BigInt(exponent - commonExponent)
    ),
    one: 1n << BigInt(-commonExponent)
  };
}

function getDotProduct(first: IntegerVector, second: IntegerVector): bigint {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function getCrossProduct(first: IntegerVector, second: IntegerVector): IntegerVector {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function compareIntegers(first: bigint, second: bigint): number {
  if (first === second) return 0;
  return first < second ? -1 : 1;
}

/** Homogeneous quaternion coefficients. Dividing each by the squared quaternion norm gives R. */
function getRotationNumerators([scalar, first, second, third]: readonly bigint[]): {
  axes: IntegerAxes;
  normSquared: bigint;
} {
  const scalarSquared = scalar ** 2n;
  const firstSquared = first ** 2n;
  const secondSquared = second ** 2n;
  const thirdSquared = third ** 2n;
  return {
    axes: [
      [
        scalarSquared + firstSquared - secondSquared - thirdSquared,
        2n * (first * second - scalar * third),
        2n * (first * third + scalar * second)
      ],
      [
        2n * (first * second + scalar * third),
        scalarSquared - firstSquared + secondSquared - thirdSquared,
        2n * (second * third - scalar * first)
      ],
      [
        2n * (first * third - scalar * second),
        2n * (second * third + scalar * first),
        scalarSquared - firstSquared - secondSquared + thirdSquared
      ]
    ],
    normSquared: scalarSquared + firstSquared + secondSquared + thirdSquared
  };
}

function getWhitenedNumerator(
  vector: IntegerVector,
  axes: IntegerAxes,
  [scaleX, scaleY, scaleZ]: IntegerVector
): IntegerVector {
  return [
    getDotProduct([axes[0][0], axes[1][0], axes[2][0]], vector) * scaleY * scaleZ,
    getDotProduct([axes[0][1], axes[1][1], axes[2][1]], vector) * scaleX * scaleZ,
    getDotProduct([axes[0][2], axes[1][2], axes[2][2]], vector) * scaleX * scaleY
  ];
}

type Fraction = {numerator: bigint; denominator: bigint};

function compareFractions(first: Fraction, second: Fraction): number {
  return compareIntegers(
    first.numerator * second.denominator,
    second.numerator * first.denominator
  );
}

function getBinaryLength(value: bigint): number {
  return value.toString(2).length;
}

// Convert a nonnegative rational to binary64 with one ties-to-even rounding.
function getFractionNumber({numerator, denominator}: Fraction): number {
  if (numerator === 0n) return 0;
  const approximateExponent = getBinaryLength(numerator) - getBinaryLength(denominator);
  const belowPower =
    approximateExponent >= 0
      ? numerator < denominator << BigInt(approximateExponent)
      : numerator << BigInt(-approximateExponent) < denominator;
  const exponent = approximateExponent - Number(belowPower);
  if (exponent > 1023) return Infinity;
  const shift = Math.max(-1074, exponent - 52);
  const dividend = shift < 0 ? numerator << BigInt(-shift) : numerator;
  const divisor = shift > 0 ? denominator << BigInt(shift) : denominator;
  const quotient = dividend / divisor;
  const twiceRemainder = 2n * (dividend % divisor);
  const roundUp = twiceRemainder > divisor || (twiceRemainder === divisor && quotient % 2n !== 0n);
  return Number(quotient + BigInt(roundUp)) * 2 ** shift;
}

function getSquareRootOfFraction({numerator, denominator}: Fraction): number {
  if (numerator === 0n) return 0;
  // Scale by an even power of two so an intermediate square cannot overflow or underflow.
  const shift = Math.floor((getBinaryLength(numerator) - getBinaryLength(denominator)) / 2);
  const scaled = getFractionNumber({
    numerator: shift < 0 ? numerator << BigInt(-2 * shift) : numerator,
    denominator: shift > 0 ? denominator << BigInt(2 * shift) : denominator
  });
  return shift < -1022
    ? Math.sqrt(scaled) * 2 ** (shift + 1022) * 2 ** -1022
    : Math.sqrt(scaled) * 2 ** shift;
}

function compareEndpoint(parameter: Fraction, distanceSquared: Fraction, endpoint: number): number {
  if (endpoint === Infinity) return -1;
  if (endpoint === -Infinity) return 1;
  const negativeDistance = parameter.numerator < 0n;
  if (negativeDistance !== endpoint < 0) return negativeDistance ? -1 : 1;
  const {
    integers: [bound],
    one
  } = encodeIntegers([endpoint]);
  const comparison = compareFractions(distanceSquared, {
    numerator: bound ** 2n,
    denominator: one ** 2n
  });
  return negativeDistance ? -comparison : comparison;
}

/** Signed stationary distance order on one ray, where both parameters share the ray's length factor. */
export function compareSplatRayProjections(first: Fraction, second: Fraction): number {
  return compareFractions(first, second);
}

/**
 * Computes the row's metric on the binary64 input geometry. The exact projection and support
 * decisions use homogeneous quaternion coefficients and integer products. The returned numbers
 * are rounded to binary64 for density and compositing.
 */
export function getSplatRayMetric(
  {position, scales, rotation}: SplatBoundaryRow,
  {origin, direction, tMin, tMax}: Required<SplatReferenceRay>,
  supportSigma: number
):
  | {
      projection: Fraction;
      t: number;
      mahalanobisSquared: number;
      deviation: number;
      inSegment: boolean;
    }
  | undefined {
  const {integers, one} = encodeIntegers([
    ...position,
    ...origin,
    ...direction,
    ...scales,
    supportSigma,
    ...rotation
  ]);
  const [
    positionX,
    positionY,
    positionZ,
    originX,
    originY,
    originZ,
    directionX,
    directionY,
    directionZ,
    scaleX,
    scaleY,
    scaleZ,
    support,
    ...quaternion
  ] = integers;
  const {axes, normSquared} = getRotationNumerators(quaternion);
  const integerScales: IntegerVector = [scaleX, scaleY, scaleZ];
  // Both whitened vectors have the same denominator, normSquared * scaleX * scaleY * scaleZ.
  const denominator = normSquared * scaleX * scaleY * scaleZ;
  const offset = getWhitenedNumerator(
    [positionX - originX, positionY - originY, positionZ - originZ],
    axes,
    integerScales
  );
  const directionWords: IntegerVector = [directionX, directionY, directionZ];
  const along = getWhitenedNumerator(directionWords, axes, integerScales);
  const alongSquared = getDotProduct(along, along);
  const cross = getCrossProduct(along, offset);
  const metricSquared = {
    numerator: getDotProduct(cross, cross),
    denominator: denominator ** 2n * alongSquared
  };
  const unitSquared = one ** 2n;
  if (compareFractions(metricSquared, {numerator: support ** 2n, denominator: unitSquared}) > 0) {
    return undefined;
  }

  // The stationary parameter multiplies the original direction. Convert its squared magnitude
  // to scene distance with |direction|². Keep the ratio for sorting without numerical ties.
  const projection = {numerator: getDotProduct(along, offset), denominator: alongSquared};
  const worldDirectionSquared = getDotProduct(directionWords, directionWords);
  const distanceSquared = {
    numerator: projection.numerator ** 2n * worldDirectionSquared,
    denominator: alongSquared ** 2n * unitSquared
  };
  const lower = compareEndpoint(projection, distanceSquared, tMin);
  const upper = compareEndpoint(projection, distanceSquared, tMax);
  const distance = getSquareRootOfFraction(distanceSquared);
  const t =
    lower === 0 ? tMin : upper === 0 ? tMax : projection.numerator < 0n ? -distance : distance;
  return {
    projection,
    t,
    mahalanobisSquared: getFractionNumber(metricSquared),
    deviation: getSquareRootOfFraction({
      numerator: worldDirectionSquared * denominator ** 2n,
      denominator: alongSquared * unitSquared
    }),
    inSegment: lower >= 0 && upper <= 0
  };
}

const CAPPED_ALPHA = {numerator: 99n, denominator: 100n};
const FULL_TRANSMITTANCE = {numerator: 1n, denominator: 1n};

/** Interprets the packed cap threshold word as decimal 0.99. */
export function getSplatReferenceThreshold(threshold: number): number {
  return threshold === Math.fround(GPU_SPLAT_MAXIMUM_ALPHA) ? GPU_SPLAT_MAXIMUM_ALPHA : threshold;
}

function getBinaryFraction(value: number): Fraction {
  const {
    integers: [numerator],
    one: denominator
  } = encodeIntegers([value]);
  return {numerator, denominator};
}

function getAlphaFraction(alpha: number): Fraction {
  return alpha === GPU_SPLAT_MAXIMUM_ALPHA ? CAPPED_ALPHA : getBinaryFraction(alpha);
}

function complement({numerator, denominator}: Fraction): Fraction {
  return {numerator: denominator - numerator, denominator};
}

function multiplyFractions(first: Fraction, second: Fraction): Fraction {
  return {
    numerator: first.numerator * second.numerator,
    denominator: first.denominator * second.denominator
  };
}

/** Rounds both products of a capped visit from the same decimal alpha and its complement. */
export function getSplatCappedVisit(incoming: number): {weight: number; transmittance: number} {
  const prefix = getBinaryFraction(incoming);
  return {
    weight: getFractionNumber(multiplyFractions(prefix, CAPPED_ALPHA)),
    transmittance: getFractionNumber(multiplyFractions(prefix, complement(CAPPED_ALPHA)))
  };
}

/** Resolves a rounded transmittance prefix against a finite floor using exact factors. */
export function getSplatTransmittanceAtFloor(
  responses: ReadonlyArray<{alpha: number}>,
  floor: number
): {transmittance: number; belowFloor: boolean} {
  let prefix = FULL_TRANSMITTANCE;
  for (const {alpha} of responses) {
    prefix = multiplyFractions(prefix, complement(getAlphaFraction(alpha)));
  }
  // Match the walks' shared floor: the product of two decimal cap complements.
  const floorFraction =
    floor === GPU_SPLAT_TRANSMITTANCE_FLOOR
      ? multiplyFractions(complement(CAPPED_ALPHA), complement(CAPPED_ALPHA))
      : getBinaryFraction(floor);
  return {
    transmittance: getFractionNumber(prefix),
    belowFloor: compareFractions(prefix, floorFraction) < 0
  };
}

function getOpacityComplement(threshold: number): Fraction | undefined {
  if (!(threshold >= 0 && threshold < 1)) return undefined;
  return complement(getAlphaFraction(getSplatReferenceThreshold(threshold)));
}

/** Selects positive-weight visits with exact opacity comparisons and a common final gate. */
export function selectSplatRayDepthResponses<Response extends {alpha: number; weight: number}>(
  responses: readonly Response[],
  minimumOpacity: number,
  firstSurfaceOpacity: number
): {firstSurface?: Response; median?: Response; maximumWeight: Response} | undefined {
  const minimum = getOpacityComplement(minimumOpacity);
  if (!minimum) return undefined;
  const firstSurfaceThreshold = getOpacityComplement(firstSurfaceOpacity);
  const medianThreshold = {numerator: 1n, denominator: 2n};
  let prefix = FULL_TRANSMITTANCE;
  let largestWeight = {numerator: 0n, denominator: 1n};
  let maximumWeight: Response | undefined;
  let firstSurface: Response | undefined;
  let median: Response | undefined;
  for (const response of responses) {
    const alpha = getAlphaFraction(response.alpha);
    const weight = multiplyFractions(prefix, alpha);
    prefix = multiplyFractions(prefix, complement(alpha));
    if (!(response.weight > 0)) continue;
    if (compareFractions(weight, largestWeight) > 0) {
      largestWeight = weight;
      maximumWeight = response;
    }
    if (!median && compareFractions(prefix, medianThreshold) <= 0) median = response;
    if (
      !firstSurface &&
      firstSurfaceThreshold &&
      compareFractions(prefix, firstSurfaceThreshold) <= 0
    ) {
      firstSurface = response;
    }
  }
  if (!maximumWeight || compareFractions(prefix, minimum) > 0) return undefined;
  return {firstSurface, median, maximumWeight};
}

function findFlooredCell(dimension: number, isAtOrAbove: (boundary: number) => boolean): number {
  let lower = -1;
  let upper = dimension + 1;
  while (upper - lower > 1) {
    const boundary = Math.floor((lower + upper) / 2);
    if (isAtOrAbove(boundary)) lower = boundary;
    else upper = boundary;
  }
  return lower;
}

/**
 * Floors both faces of the support box per axis and clamps them to the grid. Compare a face with
 * each candidate boundary by squaring its separation from the centre. This avoids both a square
 * root and an addition that can round a face to the wrong side of an exact boundary.
 */
export function getSplatSupportCellRanges(
  {position, scales, rotation}: SplatBoundaryRow,
  origin: Vector3,
  cellSize: number,
  supportSigma: number,
  dimensions: Vector3
): readonly [CellRange, CellRange, CellRange] | undefined {
  const {integers, one} = encodeIntegers([
    ...position,
    ...origin,
    ...scales,
    cellSize,
    supportSigma,
    ...rotation
  ]);
  const [
    positionX,
    positionY,
    positionZ,
    originX,
    originY,
    originZ,
    scaleX,
    scaleY,
    scaleZ,
    edge,
    support,
    ...quaternion
  ] = integers;
  const {axes, normSquared} = getRotationNumerators(quaternion);
  const midpoint: IntegerVector = [positionX - originX, positionY - originY, positionZ - originZ];
  const extentDenominator = normSquared * one;

  function getRange(axis: number): CellRange | undefined {
    const rotationAxis = axes[axis];
    const scaledAxis: IntegerVector = [
      rotationAxis[0] * scaleX,
      rotationAxis[1] * scaleY,
      rotationAxis[2] * scaleZ
    ];
    const extentNumeratorSquared = support ** 2n * getDotProduct(scaledAxis, scaledAxis);
    const dimension = dimensions[axis];
    const lower = findFlooredCell(dimension, boundary => {
      const centreAbove = midpoint[axis] - BigInt(boundary) * edge;
      return centreAbove >= 0n && (centreAbove * extentDenominator) ** 2n >= extentNumeratorSquared;
    });
    const upper = findFlooredCell(dimension, boundary => {
      const centreBelow = BigInt(boundary) * edge - midpoint[axis];
      return centreBelow <= 0n || extentNumeratorSquared >= (centreBelow * extentDenominator) ** 2n;
    });
    if (upper < 0 || lower >= dimension) return undefined;
    return [Math.max(0, lower), Math.min(dimension - 1, upper)];
  }

  const horizontal = getRange(0);
  const vertical = getRange(1);
  const depth = getRange(2);
  return horizontal && vertical && depth ? [horizontal, vertical, depth] : undefined;
}
