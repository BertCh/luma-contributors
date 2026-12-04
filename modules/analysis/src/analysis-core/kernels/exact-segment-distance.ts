// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinary64Units} from './binary64-units';

type PlanarPosition = readonly [number, number];

/** A squared distance in units of Number.MIN_VALUE squared. @internal */
export type ExactSegmentDistanceSquared = {numerator: bigint; denominator: bigint};

/** Exact squared distance from a finite XY point to a finite closed segment. @internal */
export function getExactSegmentDistanceSquared(
  point: PlanarPosition,
  start: PlanarPosition,
  end: PlanarPosition
): ExactSegmentDistanceSquared {
  const startHorizontal = getBinary64Units(start[0]);
  const startVertical = getBinary64Units(start[1]);
  const horizontal = getBinary64Units(end[0]) - startHorizontal;
  const vertical = getBinary64Units(end[1]) - startVertical;
  const offsetHorizontal = getBinary64Units(point[0]) - startHorizontal;
  const offsetVertical = getBinary64Units(point[1]) - startVertical;
  const dot = offsetHorizontal * horizontal + offsetVertical * vertical;
  if (dot <= 0n) {
    return {numerator: offsetHorizontal ** 2n + offsetVertical ** 2n, denominator: 1n};
  }
  const lengthSquared = horizontal ** 2n + vertical ** 2n;
  if (dot >= lengthSquared) {
    return {
      numerator: (offsetHorizontal - horizontal) ** 2n + (offsetVertical - vertical) ** 2n,
      denominator: 1n
    };
  }
  const determinant = offsetHorizontal * vertical - offsetVertical * horizontal;
  return {numerator: determinant ** 2n, denominator: lengthSquared};
}

/** Convert a recovered distance to coordinate units. @internal */
export function getRoundedSegmentDistance({
  numerator,
  denominator
}: ExactSegmentDistanceSquared): number {
  if (numerator === 0n) return 0;
  // Keep enough leading bits for the published distance. Radius and order comparisons use all bits.
  const numeratorShift = Math.max(0, numerator.toString(2).length - 54);
  const denominatorShift = Math.max(0, denominator.toString(2).length - 54);
  const shift = numeratorShift - denominatorShift;
  const halfShift = Math.floor(shift / 2);
  const distance = Math.sqrt(
    (Number(numerator >> BigInt(numeratorShift)) /
      Number(denominator >> BigInt(denominatorShift))) *
      2 ** (shift - 2 * halfShift)
  );
  const exponent = halfShift - 1074;
  // Split the last scale at the subnormal boundary to avoid premature underflow.
  return exponent < -1022
    ? distance * 2 ** (exponent + 1022) * 2 ** -1022
    : distance * 2 ** exponent;
}
