// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {VARIATIONAL_LCS_FRAME_WGSL} from '../variational-lcs-kernels';
import {RANKING_STATUS_FIELDS} from './variational-lcs-ranking-parameters';

export const RANKING_PLAN_HEADER_WORDS = RANKING_STATUS_FIELDS.length;
export const RANKING_PLAN_CURVE_WORDS = 3;

export const RANKING_PLAN_WGSL = /* wgsl */ `
const PLAN_HEADER_WORDS = ${RANKING_PLAN_HEADER_WORDS}u;
const PLAN_CURVE_WORDS = ${RANKING_PLAN_CURVE_WORDS}u;
${RANKING_STATUS_FIELDS.map((name, position) => `const plan_${name} = ${position}u;`).join('\n')}
// Each ranked curve record stores the source seed, inclusive vertex prefix and float32 score bits.
fn getCurveRecord(rank: u32) -> u32 {
  return planOffset + PLAN_HEADER_WORDS + PLAN_CURVE_WORDS * rank;
}`;

export const RANKING_TRACE_WGSL = /* wgsl */ `
fn getRankingTraceBase(seed: u32) -> u32 {
  return traceRowsOffset + TRACE_WORD_STRIDE * seed;
}

fn getRankingTracePoint(seed: u32, vertex: u32) -> vec2f {
  let base = getRankingTraceBase(seed);
  let firstSlot = MAXIMUM_ITERATIONS - u32(traceRows[base]);
  let offset = base + 2u + 2u * (firstSlot + vertex);
  return vec2f(traceRows[offset], traceRows[offset + 1u]);
}`;

export const RANKING_PARAMETER_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn rankingToleranceIsValid(tolerance: f32) -> bool {
  return isFiniteValue(tolerance) && tolerance >= 0.0;
}`;

export const RANKING_SCORE_WGSL = /* wgsl */ `
${VARIATIONAL_LCS_FRAME_WGSL}
${RANKING_TRACE_WGSL}

fn getRankingStretch(position: vec2f, frame: LCSFrame) -> f32 {
  let pixel = frame.inverse * (position - frame.origin);
  let minimum = vec2f(2.0);
  let maximum = vec2f(f32(WIDTH - 3u), f32(HEIGHT - 3u));
  // Match the trace stencil's two-cell domain and boundary allowance.
  let boundaryRoundoff = 4.76837158203125e-7;
  if (!finitePair(pixel) || any(pixel < minimum - boundaryRoundoff * minimum) ||
      any(pixel > maximum + boundaryRoundoff * maximum)) { return 0.0; }
  let clamped = clamp(pixel, minimum, maximum);
  let lower = vec2u(floor(clamped));
  let fraction = clamped - vec2f(lower);
  var stretch = 0.0;
  for (var corner = 0u; corner < 4u; corner++) {
    let delta = vec2u(corner % 2u, corner / 2u);
    let weights = select(vec2f(1.0) - fraction, fraction, delta != vec2u(0u));
    let weight = weights.x * weights.y;
    if (weight == 0.0) { continue; }
    let cell = (lower.y + delta.y) * WIDTH + lower.x + delta.x;
    let stretchSquared = eigenvalues[eigenvaluesOffset + 2u * cell + 1u];
    if (!isFiniteValue(stretchSquared)) { return 0.0; }
    stretch += weight * stretchSquared;
  }
  return stretch;
}`;

export const RANKING_SCORE_BODY = /* wgsl */ `
  scoreKeys[scoreKeysOffset + index] = 0u;
  seedRows[seedRowsOffset + index] = index;
  // Bit 0 is an RK2 budget stop, bit 1 is a numerical stop or unavailable score.
  let traceIssues = (iterationCodes[iterationCodesOffset + index] & 1u) |
    (2u * u32(traceRows[getRankingTraceBase(index) + 1u]));
  issueFlags[issueFlagsOffset + index] = traceIssues;
  let vertexCount = pointCounts[pointCountsOffset + index];
  if (traceIssues != 0u || vertexCount < 2u) { return; }
  let frame = getLCSFrame();
  var weakest = bitcast<f32>(0x7f7fffffu);
  for (var vertex = 0u; vertex < TRACE_POINT_STRIDE && vertex < vertexCount; vertex++) {
    let stretch = getRankingStretch(getRankingTracePoint(index, vertex), frame);
    if (!isFiniteValue(stretch) || !(stretch > 1.0)) {
      issueFlags[issueFlagsOffset + index] = 2u;
      return;
    }
    weakest = min(weakest, stretch);
  }
  // Positive finite float32 words have the same order as their unsigned bits. Zero is ineligible.
  scoreKeys[scoreKeysOffset + index] = bitcast<u32>(weakest);`;

export const RANKING_PAIR_WGSL = /* wgsl */ `
${RANKING_PARAMETER_WGSL}
${RANKING_TRACE_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${EXACT_ORIENTATION_WGSL}

struct RankingCurve {
  seed: u32,
  segments: u32,
  reversed: bool,
}

fn getOrientedRankingPoint(curve: RankingCurve, vertex: u32) -> vec2f {
  return getRankingTracePoint(curve.seed, select(vertex, curve.segments - vertex, curve.reversed));
}

fn rankingCoordinatesEqual(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  return all((firstBits == secondBits) | (((firstBits | secondBits) & vec2u(0x7fffffffu)) == vec2u(0u)));
}

fn hasSubnormalRankingCoordinate(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  return any((magnitude > vec2u(0u)) & (magnitude < vec2u(0x00800000u)));
}

fn getNextRankingCorner(curve: RankingCurve, startVertex: u32) -> u32 {
  let start = getOrientedRankingPoint(curve, startVertex);
  var vertex = startVertex + 1u;
  for (; vertex < curve.segments; vertex++) {
    let middle = getOrientedRankingPoint(curve, vertex);
    let end = getOrientedRankingPoint(curve, vertex + 1u);
    if (any(middle < min(start, end)) || any(middle > max(start, end))) { break; }
    // Only erase an in-order, exactly collinear vertex. The shared predicate returns a distinct
    // undecided code for extreme exponent spans. Keep such vertices, and keep subnormal ones.
    if (hasSubnormalRankingCoordinate(start) || hasSubnormalRankingCoordinate(middle) ||
        hasSubnormalRankingCoordinate(end)) { break; }
    let axisAligned = any((start == middle) & (middle == end));
    if (!axisAligned && orientExact(start, middle, end) != 0) { break; }
  }
  return vertex;
}

fn rankingCornersMatch(first: RankingCurve, second: RankingCurve) -> bool {
  var firstVertex = 0u;
  var secondVertex = 0u;
  for (var corner = 0u; corner < TRACE_POINT_STRIDE; corner++) {
    firstVertex = getNextRankingCorner(first, firstVertex);
    secondVertex = getNextRankingCorner(second, secondVertex);
    if (!rankingCoordinatesEqual(getOrientedRankingPoint(first, firstVertex),
        getOrientedRankingPoint(second, secondVertex))) { return false; }
    if (firstVertex == first.segments || secondVertex == second.segments) {
      return firstVertex == first.segments && secondVertex == second.segments;
    }
  }
  return false;
}

// Compare nonnegative scaled lengths without a reciprocal or conversion to unscaled f32.
fn compareRankingLengths(first: PlanarDistanceValue, second: PlanarDistanceValue) -> i32 {
  if (first.significand == 0.0 || second.significand == 0.0) {
    return i32(first.significand > 0.0) - i32(second.significand > 0.0);
  }
  if (first.exponent != second.exponent) { return select(-1, 1, first.exponent > second.exponent); }
  return i32(first.significand > second.significand) - i32(first.significand < second.significand);
}

fn isWithinRankingDistance(delta: PlanarDistanceVector, tolerance: PlanarDistanceValue) -> bool {
  return compareRankingLengths(dotPlanarDistanceVectors(delta, delta),
    multiplyPlanarDistanceValues(tolerance, tolerance)) <= 0;
}

fn getRankingEdgeLength(first: vec2f, second: vec2f) -> PlanarDistanceValue {
  return getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second));
}

fn getRankingArcLength(curve: RankingCurve) -> PlanarDistanceValue {
  var total = PlanarDistanceValue(0.0, 0);
  var previous = getOrientedRankingPoint(curve, 0u);
  for (var vertex = 1u; vertex <= curve.segments; vertex++) {
    let point = getOrientedRankingPoint(curve, vertex);
    let next = addPlanarDistanceValues(total, getRankingEdgeLength(previous, point));
    // If rounding erases any edge, its normalized interval cannot be used to certify a match.
    if (compareRankingLengths(next, total) <= 0) { return PlanarDistanceValue(0.0, 0); }
    total = next;
    previous = point;
  }
  return total;
}

struct RankingArcSegment {
  vertex: u32,
  start: vec2f,
  end: vec2f,
  startLength: PlanarDistanceValue,
  endLength: PlanarDistanceValue,
}

fn advanceRankingSegment(curve: RankingCurve, segment: RankingArcSegment) -> RankingArcSegment {
  let vertex = segment.vertex + 1u;
  let point = getOrientedRankingPoint(curve, vertex);
  return RankingArcSegment(vertex, segment.end, point, segment.endLength,
    addPlanarDistanceValues(segment.endLength, getRankingEdgeLength(segment.end, point)));
}

fn getRankingDisplacementNumerator(
  start: PlanarDistanceValue, end: PlanarDistanceValue, startWeight: PlanarDistanceValue,
  endWeight: PlanarDistanceValue, interval: PlanarDistanceValue
) -> PlanarDistanceValue {
  if (start.significand == end.significand && start.exponent == end.exponent) {
    return multiplyPlanarDistanceValues(start, interval);
  }
  return addPlanarDistanceValues(multiplyPlanarDistanceValues(start, startWeight),
    multiplyPlanarDistanceValues(end, endWeight));
}

fn rankingBreakpointIsClose(
  point: vec2f, pointTime: PlanarDistanceValue, segment: RankingArcSegment,
  otherTotal: PlanarDistanceValue, endTime: PlanarDistanceValue, tolerance: PlanarDistanceValue
) -> bool {
  let startTime = multiplyPlanarDistanceValues(segment.startLength, otherTotal);
  let endWeight = addPlanarDistanceValues(pointTime, negatePlanarDistanceValue(startTime));
  let startWeight = addPlanarDistanceValues(endTime, negatePlanarDistanceValue(pointTime));
  let interval = addPlanarDistanceValues(endTime, negatePlanarDistanceValue(startTime));
  if (endWeight.significand < 0.0 || startWeight.significand <= 0.0 || interval.significand <= 0.0) {
    return false;
  }
  let startDelta = getPlanarDistanceVector(segment.start, point);
  let endDelta = getPlanarDistanceVector(segment.end, point);
  let numerator = PlanarDistanceVector(
    getRankingDisplacementNumerator(startDelta.x, endDelta.x, startWeight, endWeight, interval),
    getRankingDisplacementNumerator(startDelta.y, endDelta.y, startWeight, endWeight, interval));
  // Compare |w0*(start-point) + w1*(end-point)| <= interval*tolerance. Taking no
  // reciprocal both avoids a rounding step at the inclusive boundary and keeps units aligned.
  return isWithinRankingDistance(numerator, multiplyPlanarDistanceValues(tolerance, interval));
}

fn rankingArclengthsMatch(first: RankingCurve, second: RankingCurve, tolerance: PlanarDistanceValue) -> bool {
  let firstTotal = getRankingArcLength(first);
  let secondTotal = getRankingArcLength(second);
  if (firstTotal.significand == 0.0 || secondTotal.significand == 0.0) { return false; }
  let zero = PlanarDistanceValue(0.0, 0);
  let firstStart = getOrientedRankingPoint(first, 0u);
  let secondStart = getOrientedRankingPoint(second, 0u);
  var firstSegment = advanceRankingSegment(first, RankingArcSegment(0u, firstStart, firstStart, zero, zero));
  var secondSegment = advanceRankingSegment(second, RankingArcSegment(0u, secondStart, secondStart, zero, zero));
  // On the common arclength scale p/firstTotal == q/secondTotal iff
  // p*secondTotal == q*firstTotal. Visit every interior breakpoint of either curve.
  for (var breakpoint = 0u; breakpoint < 2u * TRACE_POINT_STRIDE; breakpoint++) {
    let firstFinished = firstSegment.vertex == first.segments;
    let secondFinished = secondSegment.vertex == second.segments;
    if (firstFinished && secondFinished) { return true; }
    let firstTime = multiplyPlanarDistanceValues(firstSegment.endLength, secondTotal);
    let secondTime = multiplyPlanarDistanceValues(secondSegment.endLength, firstTotal);
    let order = compareRankingLengths(firstTime, secondTime);
    if (order == 0) {
      if (firstFinished || secondFinished || !isWithinRankingDistance(
          getPlanarDistanceVector(firstSegment.end, secondSegment.end), tolerance)) { return false; }
    } else if (order < 0) {
      if (firstFinished || !rankingBreakpointIsClose(firstSegment.end, firstTime, secondSegment,
          firstTotal, secondTime, tolerance)) { return false; }
    } else {
      if (secondFinished || !rankingBreakpointIsClose(secondSegment.end, secondTime, firstSegment,
          secondTotal, firstTime, tolerance)) { return false; }
    }
    if (order <= 0) { firstSegment = advanceRankingSegment(first, firstSegment); }
    if (order >= 0) { secondSegment = advanceRankingSegment(second, secondSegment); }
  }
  return false;
}

fn rankingCurvesMatch(
  first: RankingCurve, second: RankingCurve, tolerance: PlanarDistanceValue
) -> bool {
  let firstStart = getOrientedRankingPoint(first, 0u);
  let firstEnd = getOrientedRankingPoint(first, first.segments);
  let secondStart = getOrientedRankingPoint(second, 0u);
  let secondEnd = getOrientedRankingPoint(second, second.segments);
  if (rankingCoordinatesEqual(firstStart, secondStart) && rankingCoordinatesEqual(firstEnd, secondEnd) &&
      rankingCornersMatch(first, second)) { return true; }
  // Never infer exact geometric equality from rounded displacements.
  if (tolerance.significand == 0.0) { return false; }
  if (!isWithinRankingDistance(getPlanarDistanceVector(firstStart, secondStart), tolerance) ||
      !isWithinRankingDistance(getPlanarDistanceVector(firstEnd, secondEnd), tolerance)) {
    return false;
  }
  // Between successive vertices of either curve the difference is affine. The Euclidean
  // norm is convex, so the maximum is attained at one of these breakpoints.
  return rankingArclengthsMatch(first, second, tolerance);
}`;

export const RANKING_PAIR_BODY = /* wgsl */ `
  let first = index / SEED_COUNT;
  let second = index % SEED_COUNT;
  if (second >= first) { return; }
  equivalents[equivalentsOffset + index] = 0u;
  let tolerance = rankingParameters[rankingParametersOffset];
  if (!rankingToleranceIsValid(tolerance) || scoreKeys[scoreKeysOffset + first] == 0u ||
      scoreKeys[scoreKeysOffset + second] == 0u) { return; }
  let firstSegments = pointCounts[pointCountsOffset + first] - 1u;
  let secondSegments = pointCounts[pointCountsOffset + second] - 1u;
  let limit = getPlanarDistanceValue(tolerance, 0);
  for (var orientation = 0u; orientation < 2u; orientation++) {
    if (rankingCurvesMatch(RankingCurve(first, firstSegments, false),
        RankingCurve(second, secondSegments, orientation != 0u), limit)) {
      equivalents[equivalentsOffset + index] = 1u;
      return;
    }
  }`;

export const RANKING_PLAN_INITIALIZE_BODY = /* wgsl */ `
  ${RANKING_STATUS_FIELDS.map(name => `plan[planOffset + plan_${name}] = 0u;`).join('\n  ')}
  let usable = traceValidity[traceValidityOffset] != 0u &&
    rankingToleranceIsValid(rankingParameters[rankingParametersOffset]);
  plan[planOffset + plan_validity] = u32(usable);
  plan[planOffset + plan_approximation] = u32(usable);`;

export const RANKING_PLAN_EMPTY_BODY = /* wgsl */ `
  ${RANKING_PLAN_INITIALIZE_BODY}
  plan[planOffset + plan_complete] = u32(usable);`;

export const RANKING_PLAN_BODY = /* wgsl */ `
  ${RANKING_PLAN_INITIALIZE_BODY}
  if (!usable) { return; }
  var unresolved = 0u;
  var budgetStop = 0u;
  var retainedCount = 0u;
  var retainedVertices = 0u;
  var requiredCount = 0u;
  var requiredVertices = 0u;
  for (var rank = 0u; rank < SEED_COUNT; rank++) {
    let seed = sortedSeeds[sortedSeedsOffset + rank];
    let issues = issueFlags[issueFlagsOffset + seed];
    budgetStop |= issues & 1u;
    unresolved += (issues >> 1u) & 1u;
    let key = sortedKeys[sortedKeysOffset + rank];
    if (key == 0u) { continue; }
    var suppress = false;
    for (var retained = 0u; retained < requiredCount; retained++) {
      let representative = plan[getCurveRecord(retained)];
      let pairIndex = max(seed, representative) * SEED_COUNT + min(seed, representative);
      if (equivalents[equivalentsOffset + pairIndex] != 0u) { suppress = true; break; }
    }
    if (suppress) { continue; }
    requiredVertices += pointCounts[pointCountsOffset + seed];
    let record = getCurveRecord(requiredCount);
    plan[record] = seed;
    plan[record + 1u] = requiredVertices;
    plan[record + 2u] = key;
    requiredCount++;
    // Prefixes only increase. Keep a whole-curve ranked prefix, while continuing to compute
    // required counts against all representatives, including those beyond output capacity.
    if (requiredCount <= LINE_CAPACITY && requiredVertices <= VERTEX_CAPACITY) {
      retainedCount = requiredCount;
      retainedVertices = requiredVertices;
    }
  }
  plan[planOffset + plan_count] = retainedCount;
  plan[planOffset + plan_requiredCount] = requiredCount;
  plan[planOffset + plan_vertexCount] = retainedVertices;
  plan[planOffset + plan_requiredVertexCount] = requiredVertices;
  plan[planOffset + plan_overflow] = u32(retainedCount < requiredCount);
  plan[planOffset + plan_iterationLimitReached] = budgetStop;
  plan[planOffset + plan_unresolvedCount] = unresolved;
  plan[planOffset + plan_complete] = u32(retainedCount == requiredCount && budgetStop == 0u && unresolved == 0u);`;

export const RANKING_PUBLISH_LINES_BODY = /* wgsl */ `
  if (index == 0u) { offsets[offsetsOffset] = 0u; }
  if (index >= plan[planOffset + plan_count]) { return; }
  let record = getCurveRecord(index);
  sourceFeatureRows[sourceFeatureRowsOffset + index] = plan[record];
  offsets[offsetsOffset + index + 1u] = plan[record + 1u];
  scores[scoresOffset + index] = bitcast<f32>(plan[record + 2u]);`;

export const RANKING_PUBLISH_VERTICES_BODY = /* wgsl */ `
  let rank = index / TRACE_POINT_STRIDE;
  let vertex = index % TRACE_POINT_STRIDE;
  if (rank >= plan[planOffset + plan_count]) { return; }
  let record = getCurveRecord(rank);
  var first = 0u;
  if (rank > 0u) { first = plan[getCurveRecord(rank - 1u) + 1u]; }
  if (vertex >= plan[record + 1u] - first) { return; }
  let point = getRankingTracePoint(plan[record], vertex);
  let destination = 2u * (first + vertex) + rankedPositionsOffset;
  rankedPositions[destination] = point.x;
  rankedPositions[destination + 1u] = point.y;`;
