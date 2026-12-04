// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinary64Units} from '../../../analysis-core/kernels/binary64-units';
import {
  getExactSegmentDistanceSquared,
  getRoundedSegmentDistance,
  type ExactSegmentDistanceSquared
} from '../../../analysis-core/kernels/exact-segment-distance';

const MINIMUM_NORMAL_FLOAT64 = 2 ** -1022;
// Each dot or determinant has two products of coordinate differences. After division by the
// direction length, each product is bounded by the corresponding coordinate offset.
const DISTANCE_ROUNDING_MARGIN = 64 * Number.EPSILON;
const DISTANCE_ROUNDING_FLOOR = 8 * Number.MIN_VALUE;

type PlanarPosition = readonly [horizontal: number, vertical: number];

/** A closed segment in the query's planar frame. Identity is ordered by edge, then endpoint row. */
export type CPUNearestSegment = Readonly<{
  edgeIndex: number;
  /** Index of the ending vertex within the owning edge. */
  endIndex: number;
  start: PlanarPosition;
  end: PlanarPosition;
}>;

export type CPUNearestSegmentResult<Segment extends CPUNearestSegment = CPUNearestSegment> = {
  /** The original caller-owned segment. */
  segment: Segment;
  /** Fraction from the segment start, in [0, 1]. */
  fraction: number;
  distance: number;
};

type SegmentProjection = {
  fraction: number;
  distance: number;
  distanceError: number;
  exactDistanceSquared?: ExactSegmentDistanceSquared;
};

const INVALID_PROJECTION: SegmentProjection = {fraction: NaN, distance: NaN, distanceError: NaN};

function makeSegmentProjection(
  fraction: number,
  distance: number,
  absoluteError = DISTANCE_ROUNDING_FLOOR
): SegmentProjection {
  return {fraction, distance, distanceError: DISTANCE_ROUNDING_MARGIN * distance + absoluteError};
}

/** Distance lower bound from the axis-aligned box, nonpositive inside the box. */
export function getCPUNearestSegmentLowerBound(
  {start, end}: Pick<CPUNearestSegment, 'start' | 'end'>,
  point: PlanarPosition
): number {
  return Math.max(
    Math.min(start[0], end[0]) - point[0],
    point[0] - Math.max(start[0], end[0]),
    Math.min(start[1], end[1]) - point[1],
    point[1] - Math.max(start[1], end[1])
  );
}

function projectOntoSegment(
  point: PlanarPosition,
  {start, end}: Pick<CPUNearestSegment, 'start' | 'end'>
): SegmentProjection {
  const horizontal = end[0] - start[0];
  const vertical = end[1] - start[1];
  const fromStartHorizontal = point[0] - start[0];
  const fromStartVertical = point[1] - start[1];
  const fromEndHorizontal = point[0] - end[0];
  const fromEndVertical = point[1] - end[1];
  if (horizontal === 0 && vertical === 0)
    return makeSegmentProjection(0, Math.hypot(fromStartHorizontal, fromStartVertical));

  // Rescale only when the squared length leaves the normal binary64 range. In particular,
  // a nonzero segment whose squared length underflows must still have an interior fraction.
  let directionHorizontal = horizontal;
  let directionVertical = vertical;
  let directionLengthSquared = horizontal ** 2 + vertical ** 2;
  let directionScale = 1;
  if (directionLengthSquared < MINIMUM_NORMAL_FLOAT64 || !Number.isFinite(directionLengthSquared)) {
    directionScale = Math.max(Math.abs(horizontal), Math.abs(vertical));
    if (!Number.isFinite(directionScale)) return INVALID_PROJECTION;
    directionHorizontal /= directionScale;
    directionVertical /= directionScale;
    directionLengthSquared = directionHorizontal ** 2 + directionVertical ** 2;
  }
  // A subnormal dot or determinant can lose an absolute amount before division by the direction.
  const underflowError =
    DISTANCE_ROUNDING_FLOOR /
    Math.min(1, Math.max(Math.abs(directionHorizontal), Math.abs(directionVertical)));
  const startDot =
    fromStartHorizontal * directionHorizontal + fromStartVertical * directionVertical;
  if (startDot <= 0)
    return makeSegmentProjection(
      0,
      Math.hypot(fromStartHorizontal, fromStartVertical),
      underflowError
    );
  const endDot = fromEndHorizontal * directionHorizontal + fromEndVertical * directionVertical;
  if (endDot >= 0)
    return makeSegmentProjection(1, Math.hypot(fromEndHorizontal, fromEndVertical), underflowError);
  if (!Number.isFinite(startDot) || !Number.isFinite(endDot)) return INVALID_PROJECTION;

  const fraction = Math.min(1, startDot / directionScale / directionLengthSquared);
  if (vertical === 0)
    return makeSegmentProjection(fraction, Math.abs(fromStartVertical), underflowError);
  if (horizontal === 0)
    return makeSegmentProjection(fraction, Math.abs(fromStartHorizontal), underflowError);

  // Use the same anchor in either direction so a road and its reverse measure the same
  // perpendicular distance. Reconstructing the foot can move it off an exactly collinear fix.
  const reverse = start[0] > end[0];
  const firstProduct = (reverse ? fromEndHorizontal : fromStartHorizontal) * directionVertical;
  const secondProduct = (reverse ? fromEndVertical : fromStartVertical) * directionHorizontal;
  const determinant = Math.abs(firstProduct - secondProduct);
  if (!Number.isFinite(determinant)) return INVALID_PROJECTION;
  const distance = determinant / Math.hypot(directionHorizontal, directionVertical);
  if (
    determinant <=
    DISTANCE_ROUNDING_MARGIN * Math.max(Math.abs(firstProduct), Math.abs(secondProduct)) +
      DISTANCE_ROUNDING_FLOOR
  ) {
    const exactDistanceSquared = getExactSegmentDistanceSquared(point, start, end);
    const rounded = getRoundedSegmentDistance(exactDistanceSquared);
    const recovered =
      exactDistanceSquared.numerator === 0n ? 0 : Math.max(Number.MIN_VALUE, rounded);
    return {...makeSegmentProjection(fraction, recovered), exactDistanceSquared};
  }
  // Dividing by the direction length bounds the cross-product error by the point offsets.
  // Include both endpoints to cover uncertainty in the dot sign at either clamp boundary.
  const offsetMagnitude = Math.max(
    Math.abs(fromStartHorizontal),
    Math.abs(fromStartVertical),
    Math.abs(fromEndHorizontal),
    Math.abs(fromEndVertical)
  );
  return makeSegmentProjection(
    fraction,
    distance,
    DISTANCE_ROUNDING_MARGIN * offsetMagnitude + underflowError
  );
}

/**
 * Project onto a closed segment in a shared plane. Use a local frame that keeps coordinate
 * differences, interior projection dot products and determinants finite. Outside that range
 * the projection may return NaN for both values.
 */
export function getCPUNearestSegmentProjection(
  point: PlanarPosition,
  segment: Pick<CPUNearestSegment, 'start' | 'end'>
): {fraction: number; distance: number} {
  const {fraction, distance} = projectOntoSegment(point, segment);
  return {fraction, distance};
}

/**
 * Nearest closed segment to one point using the original binary64 coordinates in a shared planar
 * frame. The radius is inclusive and ties prefer the lowest edge index, then lowest end index.
 * A seed, when supplied, must be a member of the search's segments. It tightens the initial bound
 * under the same distance and tie rules. The result is null for a miss, a nonfinite
 * point, or a negative/NaN radius. Nonfinite segment rows are skipped. Infinity allows an
 * unbounded search. Work is linear in the number of segments, with constant scratch space.
 *
 * What differs from the GPU contributor:
 * - This host function uses original coordinates, no packed views, and no GPU candidate budget.
 *   Box pruning skips a projection only if its lower bound exceeds the current inclusive radius.
 * - The distance and fraction stay float64. Ambiguous radius and ordering decisions compare
 *   exact squared distances on the binary64 lattice. The radius zero therefore requires exact
 *   collinearity and closed-segment containment. Use a frame with finite coordinate differences,
 *   interior projection dot products and determinants. Candidates with an unrepresentable
 *   interior projection or distance are skipped.
 * - The result retains both caller segment identifiers. A miss is null instead of packed words.
 *   The caller handles geodesy, source-coordinate interpolation and whole-edge fractions.
 */
export function computeNearestSegmentOnCPU<Segment extends CPUNearestSegment>(
  segments: Iterable<Segment>,
  point: PlanarPosition,
  maximumDistance: number,
  seed?: Segment
): CPUNearestSegmentResult<Segment> | null {
  if (!Number.isFinite(point[0]) || !Number.isFinite(point[1]) || !(maximumDistance >= 0))
    return null;
  type Candidate = SegmentProjection & {segment: Segment};
  const getExactDistance = (candidate: Candidate) => {
    const {start, end} = candidate.segment;
    candidate.exactDistanceSquared ??= getExactSegmentDistanceSquared(point, start, end);
    return candidate.exactDistanceSquared;
  };
  let exactRadiusSquared: bigint | undefined;
  const readCandidate = (segment: Segment, pruningDistance: number): Candidate | null => {
    if (!(getCPUNearestSegmentLowerBound(segment, point) <= pruningDistance)) return null;
    const projection = projectOntoSegment(point, segment);
    const {fraction, distance, distanceError} = projection;
    if (!Number.isFinite(fraction) || !Number.isFinite(distance)) return null;
    const candidate = {segment, ...projection};
    const radiusDelta = distance - maximumDistance;
    if (maximumDistance !== 0 && radiusDelta > distanceError) return null;
    if (
      maximumDistance === 0 ||
      (Number.isFinite(maximumDistance) && Math.abs(radiusDelta) <= distanceError)
    ) {
      exactRadiusSquared ??= getBinary64Units(maximumDistance) ** 2n;
      const {numerator, denominator} = getExactDistance(candidate);
      if (numerator > exactRadiusSquared * denominator) return null;
      candidate.distance = Math.min(distance, maximumDistance);
    }
    return candidate;
  };
  let best = seed ? readCandidate(seed, maximumDistance) : null;
  for (const segment of segments) {
    if (segment === seed) continue;
    const pruningDistance = best
      ? Math.min(maximumDistance, best.distance + best.distanceError)
      : maximumDistance;
    const candidate = readCandidate(segment, pruningDistance);
    if (!candidate) continue;
    if (best) {
      let order = candidate.distance - best.distance;
      if (Math.abs(order) <= candidate.distanceError + best.distanceError) {
        const first = getExactDistance(candidate);
        const second = getExactDistance(best);
        const difference =
          first.numerator * second.denominator - second.numerator * first.denominator;
        order = difference < 0n ? -1 : difference > 0n ? 1 : 0;
      }
      if (
        order > 0 ||
        (order === 0 &&
          (segment.edgeIndex > best.segment.edgeIndex ||
            (segment.edgeIndex === best.segment.edgeIndex &&
              segment.endIndex >= best.segment.endIndex)))
      )
        continue;
    }
    best = candidate;
  }
  return best && {segment: best.segment, fraction: best.fraction, distance: best.distance};
}
