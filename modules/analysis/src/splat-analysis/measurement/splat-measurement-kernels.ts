// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FRAME_DYADIC_WGSL} from '../operations/splat-frame-dyadic-wgsl';

/** Geometry of the sampled isosurface. Packed float32x3 positions have a three-word stride. */
export const SPLAT_MEASUREMENT_GEOMETRY_WGSL = /* wgsl */ `
struct MeasurementTriangle {
  first: vec3f,
  second: vec3f,
  third: vec3f,
}

fn measurementMaxComponent(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn measurementLength(value: vec3f) -> f32 {
  let magnitude = measurementMaxComponent(value);
  if (magnitude == 0.0) { return 0.0; }
  return magnitude * length(value / magnitude);
}

fn measurementUnit(value: vec3f) -> vec3f {
  let magnitude = measurementMaxComponent(value);
  if (magnitude == 0.0) { return vec3f(0.0); }
  let exponent = frexp(magnitude).exp;
  let scaled = ldexp(value, vec3i(-exponent));
  return scaled / length(scaled);
}
`;

/** Operations on a point, segment, plane or triangle against one isosurface triangle. */
export const SPLAT_MEASUREMENT_DISTANCE_WGSL = /* wgsl */ `
// Distances are nonnegative. A negative candidate denotes insufficient geometric precision.
const MEASUREMENT_AMBIGUOUS_DISTANCE: f32 = -1.0;
// Reject segment arithmetic when endpoint rounding can erase a material part of an altitude.
const MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION: f32 = 0x1p-17f;

fn measurementTriangleNormal(triangle: MeasurementTriangle) -> vec3f {
  return measurementUnit(cross(
    measurementUnit(triangle.second - triangle.first),
    measurementUnit(triangle.third - triangle.first)
  ));
}

// Translate to the triangle's first vertex. Projecting onto the plane does not change the
// three inward half-space tests because each side plane contains the triangle normal.
fn measurementInsideFace(point: vec3f, second: vec3f, third: vec3f, normal: vec3f) -> bool {
  return dot(cross(second, point), normal) >= 0.0 &&
    dot(cross(third - second, point - second), normal) >= 0.0 &&
    dot(cross(-third, point - third), normal) >= 0.0;
}

fn measurementPointSegment(point: vec3f, start: vec3f, end: vec3f) -> f32 {
  let edge = end - start;
  let direction = measurementUnit(edge);
  let offset = point - start;
  let along = clamp(dot(offset, direction), 0.0, measurementLength(edge));
  return measurementLength(offset - along * direction);
}

fn measurementPointTriangle(point: vec3f, triangle: MeasurementTriangle) -> f32 {
  let normal = measurementTriangleNormal(triangle);
  let offset = point - triangle.first;
  if (any(normal != vec3f(0.0)) &&
      measurementInsideFace(offset, triangle.second - triangle.first, triangle.third - triangle.first, normal)) {
    return abs(dot(offset, normal));
  }
  return min(
    measurementPointSegment(point, triangle.first, triangle.second),
    min(measurementPointSegment(point, triangle.second, triangle.third),
        measurementPointSegment(point, triangle.third, triangle.first))
  );
}

fn measurementSegmentSegment(firstStart: vec3f, firstEnd: vec3f, secondStart: vec3f, secondEnd: vec3f) -> f32 {
  // A closest endpoint covers all constrained optima and the parallel or collapsed cases.
  var best = min(
    min(measurementPointSegment(firstStart, secondStart, secondEnd),
        measurementPointSegment(firstEnd, secondStart, secondEnd)),
    min(measurementPointSegment(secondStart, firstStart, firstEnd),
        measurementPointSegment(secondEnd, firstStart, firstEnd))
  );
  let firstEdge = firstEnd - firstStart;
  let secondEdge = secondEnd - secondStart;
  let firstDirection = measurementUnit(firstEdge);
  let secondDirection = measurementUnit(secondEdge);
  let crossDirection = cross(firstDirection, secondDirection);
  let crossLength = measurementLength(crossDirection);
  if (crossLength > 0.0) {
    // Project the line-line equations onto the unit cross direction. Use the cross
    // length directly instead of subtracting the square of a near-unit dot product.
    let perpendicular = crossDirection / crossLength;
    let offset = secondStart - firstStart;
    let firstAlong = dot(cross(offset, secondDirection), perpendicular);
    let secondAlong = dot(cross(offset, firstDirection), perpendicular);
    if (firstAlong >= 0.0 && firstAlong <= measurementLength(firstEdge) * crossLength &&
        secondAlong >= 0.0 && secondAlong <= measurementLength(secondEdge) * crossLength) {
      let delta = (firstAlong / crossLength) * firstDirection - offset -
        (secondAlong / crossLength) * secondDirection;
      best = min(best, measurementLength(delta));
    }
  }
  return best;
}

fn measurementSegmentTriangle(start: vec3f, end: vec3f, triangle: MeasurementTriangle) -> f32 {
  if (all(start == end)) { return measurementPointTriangle(start, triangle); }
  if (all(start == triangle.first) || all(start == triangle.second) || all(start == triangle.third) ||
      all(end == triangle.first) || all(end == triangle.second) || all(end == triangle.third)) {
    return 0.0;
  }
  let normal = measurementTriangleNormal(triangle);
  let startOffset = start - triangle.first;
  let endOffset = end - triangle.first;
  let second = triangle.second - triangle.first;
  let third = triangle.third - triangle.first;
  let longestEdge = max(measurementLength(second),
    max(measurementLength(third), measurementLength(third - second)));
  let twiceArea = measurementLength(cross(second, third));
  let altitude = select(longestEdge, twiceArea / max(longestEdge, 0x1p-126f), twiceArea > 0.0);
  let offsetScale = max(measurementMaxComponent(startOffset), measurementMaxComponent(endOffset));
  if (longestEdge == 0.0) {
    let distance = measurementPointSegment(triangle.first, start, end);
    return select(distance, MEASUREMENT_AMBIGUOUS_DISTANCE,
      distance <= offsetScale * MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION);
  }
  if (altitude > 0.0 && offsetScale * MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION >= altitude) {
    return MEASUREMENT_AMBIGUOUS_DISTANCE;
  }
  let startSide = dot(startOffset, normal);
  let endSide = dot(endOffset, normal);
  if ((startSide < 0.0 && endSide > 0.0) || (startSide > 0.0 && endSide < 0.0)) {
    // A piercing segment can have both endpoints and all edge-edge distances positive.
    let fraction = startSide / (startSide - endSide);
    let crossing = mix(startOffset, endOffset, fraction);
    if (measurementInsideFace(crossing, second, third, normal)) {
      return 0.0;
    }
  }
  let endpoints = min(measurementPointTriangle(start, triangle), measurementPointTriangle(end, triangle));
  return min(endpoints, min(
    measurementSegmentSegment(start, end, triangle.first, triangle.second),
    min(measurementSegmentSegment(start, end, triangle.second, triangle.third),
        measurementSegmentSegment(start, end, triangle.third, triangle.first))
  ));
}

fn measurementMergeDistances(first: f32, second: f32) -> f32 {
  // An intersection is conclusive even when another primitive is unresolved.
  return select(min(first, second), 0.0, first == 0.0 || second == 0.0);
}

fn measurementTriangleTriangle(first: MeasurementTriangle, second: MeasurementTriangle) -> f32 {
  let firstMinimum = measurementMergeDistances(
    measurementSegmentTriangle(first.first, first.second, second),
    measurementMergeDistances(measurementSegmentTriangle(first.second, first.third, second),
        measurementSegmentTriangle(first.third, first.first, second))
  );
  if (firstMinimum == 0.0) { return 0.0; }
  return measurementMergeDistances(firstMinimum, measurementMergeDistances(
    measurementSegmentTriangle(second.first, second.second, first),
    measurementMergeDistances(measurementSegmentTriangle(second.second, second.third, first),
        measurementSegmentTriangle(second.third, second.first, first))
  ));
}
`;

const SPLAT_MEASUREMENT_PLANE_WGSL = /* wgsl */ `
${SPLAT_FRAME_DYADIC_WGSL}

fn measurementNonzeroProductExponent(term: FrameDyadic) -> i32 {
  return select(2048, term.exponent, term.words.x != 0u);
}

fn measurementPlaneVertexSide(
  point: vec3f, origin: vec3f, normal: vec3f,
  normalExponent: i32, scaledNormalLength: f32
) -> vec3f {
  // Preserve the small residual when a remote plane origin cancels in its signed projection.
  // Each dyadic product is exact for the original float32 coordinates and normal.
  let pointHorizontal = getFrameProduct(point.x, normal.x);
  let pointVertical = getFrameProduct(point.y, normal.y);
  let pointDepth = getFrameProduct(point.z, normal.z);
  let originHorizontal = getFrameProduct(-origin.x, normal.x);
  let originVertical = getFrameProduct(-origin.y, normal.y);
  let originDepth = getFrameProduct(-origin.z, normal.z);
  let zero = FRAME_DYADIC_ZERO;
  let pointProjection = sumFrameTerms(pointHorizontal, pointVertical, pointDepth, zero, zero);
  let originProjection = sumFrameTerms(originHorizontal, originVertical, originDepth, zero, zero);
  let projection = sumFrameTerms(pointProjection, originProjection, zero, zero, zero);
  var distance = 0.0;
  if (projection.words.x != 0u) {
    distance = ldexp(getFrameDyadicFraction(projection), projection.exponent + 121 - normalExponent)
      / scaledNormalLength;
  }

  let largestExponent = max(
    max(pointHorizontal.exponent, max(pointVertical.exponent, pointDepth.exponent)),
    max(originHorizontal.exponent, max(originVertical.exponent, originDepth.exponent))
  );
  let smallestExponent = min(
    min(measurementNonzeroProductExponent(pointHorizontal),
      min(measurementNonzeroProductExponent(pointVertical), measurementNonzeroProductExponent(pointDepth))),
    min(measurementNonzeroProductExponent(originHorizontal),
      min(measurementNonzeroProductExponent(originVertical), measurementNonzeroProductExponent(originDepth)))
  );
  // Six 48-bit products fit exactly if their leading exponents span at most 64 bits.
  // Beyond that span, bound discarded bits at both alignment stages before certifying a zero.
  let magnitude = max(measurementMaxComponent(point), measurementMaxComponent(origin));
  let uncertain = largestExponent - smallestExponent > 64 ||
    (projection.words.x != 0u && abs(distance) < 0x1p-126f);
  let allowance = select(0.0, max(0x1p-126f, magnitude * 0x1p-113f), uncertain);
  return vec3f(distance, distance - allowance, distance + allowance);
}

fn measurementPlaneTriangle(origin: vec3f, normal: vec3f, triangle: MeasurementTriangle) -> f32 {
  let exponent = frexp(measurementMaxComponent(normal)).exp;
  let scaledLength = length(ldexp(normal, vec3i(-exponent)));
  let first = measurementPlaneVertexSide(triangle.first, origin, normal, exponent, scaledLength);
  let second = measurementPlaneVertexSide(triangle.second, origin, normal, exponent, scaledLength);
  let third = measurementPlaneVertexSide(triangle.third, origin, normal, exponent, scaledLength);
  let lower = min(first, min(second, third));
  let upper = max(first, max(second, third));
  if (lower.y > 0.0) { return lower.x; }
  if (upper.z < 0.0) { return -upper.x; }
  if (lower.z <= 0.0 && upper.y >= 0.0) { return 0.0; }
  return MEASUREMENT_AMBIGUOUS_DISTANCE;
}
`;

// This encoding supports a uint32 minimum reduction over nonnegative finite distances.
// The three special words sort above finite values; each has a distinct publication rule.
export const SPLAT_MEASUREMENT_OUTCOME_WGSL = /* wgsl */ `
const MEASUREMENT_NO_SURFACE: u32 = 0x7f800000u;
const MEASUREMENT_INVALID_QUERY: u32 = 0x7fc00001u;
const MEASUREMENT_UNRESOLVED: u32 = 0x7fc00002u;
const MEASUREMENT_MISSING: u32 = 0x7fc00000u;
`;

export const SPLAT_MEASUREMENT_READ_TRIANGLE_WGSL = /* wgsl */ `
fn measurementReadTriangle(row: u32) -> MeasurementTriangle {
  let base = positionsOffset + row * 9u;
  return MeasurementTriangle(
    vec3f(positions[base], positions[base + 1u], positions[base + 2u]),
    vec3f(positions[base + 3u], positions[base + 4u], positions[base + 5u]),
    vec3f(positions[base + 6u], positions[base + 7u], positions[base + 8u])
  );
}
`;

/** Traverses the published GPUBVH's complete binary layout without a data-sized stack. */
export function getSplatMeasurementTraversalWGSL(
  leafCapacity: number,
  maximumVisitedNodes: number,
  kind: 'point' | 'segment' | 'plane' | 'triangle'
): string {
  const candidate = {
    point: 'measurementPointTriangle(query.first, triangle)',
    segment: 'measurementSegmentTriangle(query.first, query.second, triangle)',
    plane: 'measurementPlaneTriangle(query.first, query.second, triangle)',
    triangle: 'measurementTriangleTriangle(query, triangle)'
  }[kind];
  const lowerBound =
    kind === 'plane'
      ? /* wgsl */ `
  let normal = measurementUnit(query.second);
  let firstDelta = select(upper, lower, normal >= vec3f(0.0)) - query.first;
  let lastDelta = select(lower, upper, normal >= vec3f(0.0)) - query.first;
  let planeLower = dot(firstDelta, normal);
  let planeUpper = dot(lastDelta, normal);
  // Conservatively widen the interval to allow dot-product rounding near the plane.
  let magnitude = max(measurementMaxComponent(firstDelta), measurementMaxComponent(lastDelta));
  return max(0.0, max(planeLower, -planeUpper) - magnitude * 0.000001);
`
      : /* wgsl */ `
  let queryLower = min(query.first, min(query.second, query.third));
  let queryUpper = max(query.first, max(query.second, query.third));
  let gap = max(vec3f(0.0), max(lower - queryUpper, queryLower - upper));
  return measurementLength(gap) * 0.999999;
`;

  return /* wgsl */ `
${SPLAT_MEASUREMENT_OUTCOME_WGSL}
${SPLAT_MEASUREMENT_DISTANCE_WGSL}
${kind === 'plane' ? SPLAT_MEASUREMENT_PLANE_WGSL : ''}
${SPLAT_MEASUREMENT_READ_TRIANGLE_WGSL}
const MEASUREMENT_INTERNAL_COUNT: u32 = ${leafCapacity - 1}u;
const MEASUREMENT_VISIT_LIMIT: u32 = ${maximumVisitedNodes}u;
const MEASUREMENT_STACK_LENGTH: u32 = ${Math.log2(leafCapacity) + 1}u;
const MEASUREMENT_EMPTY_BOUND: f32 = 1.0e30;

struct MeasurementVisit {
  node: u32,
  lowerBound: f32,
}

fn measurementLowerBound(query: MeasurementTriangle, node: u32) -> f32 {
  let minimumBase = nodeMinimaOffset + node * 3u;
  let maximumBase = nodeMaximaOffset + node * 3u;
  let lower = vec3f(nodeMinima[minimumBase], nodeMinima[minimumBase + 1u], nodeMinima[minimumBase + 2u]);
  let upper = vec3f(nodeMaxima[maximumBase], nodeMaxima[maximumBase + 1u], nodeMaxima[maximumBase + 2u]);
  if (any(lower > upper)) { return MEASUREMENT_EMPTY_BOUND; }
  ${lowerBound}
}

fn measureNearestTriangle(query: MeasurementTriangle) -> u32 {
  var stack: array<MeasurementVisit, MEASUREMENT_STACK_LENGTH>;
  var pending = 1u;
  var best = MEASUREMENT_EMPTY_BOUND;
  var ambiguousBound = MEASUREMENT_EMPTY_BOUND;
  stack[0u] = MeasurementVisit(0u, measurementLowerBound(query, 0u));
  // A depth-first walk keeps at most one postponed sibling per depth. Push far first so the
  // smaller lower bound is popped next. Empty nodes have reversed bounds and are never expanded.
  // contract-allow: single-invocation Bounded complete-binary BVH walk. Construction caps
  // maximumVisitedNodes and publication counts queries left unresolved by the visit budget.
  for (var visited = 0u; visited < MEASUREMENT_VISIT_LIMIT && pending > 0u; visited++) {
    pending--;
    let next = stack[pending];
    if (next.lowerBound > best || next.lowerBound == MEASUREMENT_EMPTY_BOUND) { continue; }
    if (next.node < MEASUREMENT_INTERNAL_COUNT) {
      let childBase = nodeChildrenOffset + 2u * next.node;
      let left = nodeChildren[childBase];
      let right = nodeChildren[childBase + 1u];
      let leftBound = measurementLowerBound(query, left);
      let rightBound = measurementLowerBound(query, right);
      let leftNearer = leftBound <= rightBound;
      let farther = MeasurementVisit(select(left, right, leftNearer), max(leftBound, rightBound));
      let nearer = MeasurementVisit(select(right, left, leftNearer), min(leftBound, rightBound));
      if (farther.lowerBound <= best && farther.lowerBound < MEASUREMENT_EMPTY_BOUND) {
        stack[pending] = farther;
        pending++;
      }
      if (nearer.lowerBound <= best && nearer.lowerBound < MEASUREMENT_EMPTY_BOUND) {
        stack[pending] = nearer;
        pending++;
      }
    } else {
      let sourceRow = leafIds[leafIdsOffset + next.node - MEASUREMENT_INTERNAL_COUNT];
      let triangle = measurementReadTriangle(sourceRow);
      let candidateDistance = ${candidate};
      if (candidateDistance < 0.0) {
        ambiguousBound = min(ambiguousBound, next.lowerBound);
        continue;
      }
      best = min(best, candidateDistance);
      if (best == 0.0) { return 0u; }
    }
  }
  if (pending > 0u || (ambiguousBound < MEASUREMENT_EMPTY_BOUND && ambiguousBound <= best)) {
    return MEASUREMENT_UNRESOLVED;
  }
  if (best == MEASUREMENT_EMPTY_BOUND) { return MEASUREMENT_NO_SURFACE; }
  return bitcast<u32>(best);
}
`;
}
