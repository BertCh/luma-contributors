// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {FIND_LINE_WGSL} from '../line-segmentize/line-segmentize-kernels';
import {NETWORK_CONFLATION_MAXIMUM_COORDINATE} from './network-conflation-parameters';

export const CONFLATION_SEGMENT_WORDS = 8;
export const CONFLATION_SCORE_WORDS = 11;
export const CONFLATION_RESULT_WORDS = 6;

export const CONFLATION_MISSING_WGSL = /* wgsl */ `
const NO_MATCH: u32 = 0xffffffffu;
const MISSING_FLOAT_BITS: u32 = 0x7fc00000u;
`;

export const CONFLATION_VERTEX_WGSL = /* wgsl */ `
fn loadVertex(row: u32) -> vec2f {
  let base = positionsOffset + 2u * row;
  return vec2f(positions[base], positions[base + 1u]);
}
`;

/** Segment table: endpoints (4 words), feature row, line length, prefix length, segment length. */
export function getConflationSegmentTableWGSL(featureCount: number): string {
  return /* wgsl */ `
const LINE_COUNT: u32 = ${featureCount}u;
const SEGMENT_WORDS: u32 = ${CONFLATION_SEGMENT_WORDS}u;
${FIND_LINE_WGSL}
${CONFLATION_VERTEX_WGSL}
`;
}

export const CONFLATION_SEGMENT_TABLE_BODY = /* wgsl */ `
  let segmentBase = segmentsOffset + index * SEGMENT_WORDS;
  segments[segmentBase + 4u] = NO_LINE;
  let boundsBase = 2u * index;
  minima[minimaOffset + boundsBase] = 3.4028234e38;
  minima[minimaOffset + boundsBase + 1u] = 3.4028234e38;
  maxima[maximaOffset + boundsBase] = -3.4028234e38;
  maxima[maximaOffset + boundsBase + 1u] = -3.4028234e38;
  let feature = findLine(index);
  if (feature == NO_LINE) { return; }
  let endRow = lineOffsets[lineOffsetsOffset + feature + 1u] - 1u;
  if (index >= endRow) { return; }
  let first = loadVertex(index);
  let second = loadVertex(index + 1u);
  let segmentLength = distance(first, second);
  if (!(segmentLength > 0.0)) { return; }
  let lineLength = measures[measuresOffset + endRow];
  if (!(lineLength > 0.0)) { return; }
  segments[segmentBase] = bitcast<u32>(first.x);
  segments[segmentBase + 1u] = bitcast<u32>(first.y);
  segments[segmentBase + 2u] = bitcast<u32>(second.x);
  segments[segmentBase + 3u] = bitcast<u32>(second.y);
  segments[segmentBase + 4u] = feature;
  segments[segmentBase + 5u] = bitcast<u32>(lineLength);
  segments[segmentBase + 6u] = bitcast<u32>(measures[measuresOffset + index]);
  segments[segmentBase + 7u] = bitcast<u32>(segmentLength);
  let minimum = min(first, second);
  let maximum = max(first, second);
  minima[minimaOffset + boundsBase] = minimum.x;
  minima[minimaOffset + boundsBase + 1u] = minimum.y;
  maxima[maximaOffset + boundsBase] = maximum.x;
  maxima[maximaOffset + boundsBase + 1u] = maximum.y;
`;

/** Ordered, normalized high/low target stations are carried through interval union. */
export const CONFLATION_STATION_ORDER_WGSL = /* wgsl */ `
fn stationLess(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn orderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
  return bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
}

fn fromOrderedFloat(key: u32) -> f32 {
  return bitcast<f32>(key ^ select(0xffffffffu, 0x80000000u, (key & 0x80000000u) != 0u));
}

fn orderedStation(station: vec2f) -> vec2u {
  return vec2u(orderedFloat(station.x), orderedFloat(station.y));
}
`;

export const CONFLATION_STATION_MATH_WGSL = /* wgsl */ `
${CONFLATION_STATION_ORDER_WGSL}
const STATION_ZERO: vec2f = vec2f(0.0);
const STATION_ONE: vec2f = vec2f(1.0, 0.0);

fn stationSpan(lower: vec2f, upper: vec2f) -> f32 {
  if (!stationLess(lower, upper)) { return 0.0; }
  return sub_fp64(upper, lower).x;
}

fn interpolateStation(first: vec2f, second: vec2f, fraction: vec2f) -> vec2f {
  if (fraction.x >= 0.5) {
    return sum_fp64(second, mul_fp64(sub_fp64(first, second), sub_fp64(STATION_ONE, fraction)));
  }
  return sum_fp64(first, mul_fp64(sub_fp64(second, first), fraction));
}
`;

/** Score words: target stations (4), source measures (2), signed endpoint deviations (2),
 * direction cosine, target segment length and projected overlap length. */
export const CONFLATION_SCORE_WGSL = /* wgsl */ `
${CONFLATION_MISSING_WGSL}
${CONFLATION_STATION_MATH_WGSL}
${EXACT_ORIENTATION_WGSL}
const SEGMENT_WORDS: u32 = ${CONFLATION_SEGMENT_WORDS}u;
const SCORE_WORDS: u32 = ${CONFLATION_SCORE_WORDS}u;
// Each product uses two deltas bounded by twice the maximum coordinate. Leave a
// factor of two above the sum of two such products for the overflow guard.
const CROSS_MAGNITUDE_BOUND: f32 = ${16 * NETWORK_CONFLATION_MAXIMUM_COORDINATE ** 2};

struct TargetInterval {
  lower: vec2f,
  upper: vec2f,
}

fn subtractPosition(first: vec2f, second: vec2f) -> vec4f {
  return vec4f(sub_fp64(vec2f(first.x, 0.0), vec2f(second.x, 0.0)),
    sub_fp64(vec2f(first.y, 0.0), vec2f(second.y, 0.0)));
}

fn projectAlong(first: vec4f, second: vec4f) -> vec2f {
  return sum_fp64(mul_fp64(first.xy, second.xy), mul_fp64(first.zw, second.zw));
}

fn projectAcross(first: vec4f, second: vec4f) -> vec2f {
  return sub_fp64(mul_fp64(first.xy, second.zw), mul_fp64(first.zw, second.xy));
}

fn directionWithinLimit(sourceDelta: vec4f, targetDelta: vec4f, tangent: f32, undirected: bool) -> bool {
  let directionDot = projectAlong(sourceDelta, targetDelta);
  let allowedDot = select(directionDot, -directionDot, undirected && stationLess(directionDot, STATION_ZERO));
  if (!stationLess(STATION_ZERO, allowedDot)) { return false; }
  let directionCross = projectAcross(sourceDelta, targetDelta);
  let absoluteCross = select(directionCross, -directionCross, stationLess(directionCross, STATION_ZERO));
  if (all(absoluteCross == STATION_ZERO)) { return true; }
  // Below 2^24 the product fits in f32 at the coordinate cap. For larger tangents,
  // a product above CROSS_MAGNITUDE_BOUND is already greater than any possible cross.
  if (tangent > 16777216.0 && allowedDot.x > CROSS_MAGNITUDE_BOUND / tangent) { return true; }
  return stationLess(absoluteCross, mul_fp64(allowedDot, vec2f(tangent, 0.0)));
}

// The signed endpoint values are relative to the relevant boundary. Keep the
// small distance to the nearer endpoint when forming a crossing close to 0 or 1.
fn clipNonnegative(interval: TargetInterval, first: vec2f, second: vec2f) -> TargetInterval {
  let firstOutside = stationLess(first, STATION_ZERO);
  let secondOutside = stationLess(second, STATION_ZERO);
  if (firstOutside == secondOutside) {
    if (firstOutside) { return TargetInterval(STATION_ZERO, STATION_ZERO); }
    return interval;
  }
  let magnitude = sub_fp64(select(first, second, firstOutside), select(second, first, firstOutside));
  var crossing = STATION_ZERO;
  if (abs(first.x) <= abs(second.x)) {
    crossing = div_fp64(select(first, -first, firstOutside), magnitude);
  } else {
    crossing = sub_fp64(STATION_ONE, div_fp64(select(second, -second, secondOutside), magnitude));
  }
  var result = interval;
  if (firstOutside && stationLess(result.lower, crossing)) { result.lower = crossing; }
  if (secondOutside && stationLess(crossing, result.upper)) { result.upper = crossing; }
  return result;
}
`;

export const CONFLATION_SCORE_BODY = /* wgsl */ `
  pairKeys[pairKeysOffset + index] = NO_MATCH;
  let pairBase = candidatePairsOffset + 2u * index;
  let targetRow = candidatePairs[pairBase];
  let sourceRow = candidatePairs[pairBase + 1u];
  if (targetRow == NO_MATCH) { return; }
  let targetBase = targetSegmentsOffset + targetRow * SEGMENT_WORDS;
  let sourceBase = sourceSegmentsOffset + sourceRow * SEGMENT_WORDS;
  let targetFeature = targetSegments[targetBase + 4u];
  let sourceFeature = sourceSegments[sourceBase + 4u];
  if (targetFeature == NO_MATCH || sourceFeature == NO_MATCH) { return; }
  let targetStart = vec2f(bitcast<f32>(targetSegments[targetBase]), bitcast<f32>(targetSegments[targetBase + 1u]));
  let targetEnd = vec2f(bitcast<f32>(targetSegments[targetBase + 2u]), bitcast<f32>(targetSegments[targetBase + 3u]));
  let sourceStart = vec2f(bitcast<f32>(sourceSegments[sourceBase]), bitcast<f32>(sourceSegments[sourceBase + 1u]));
  let sourceEnd = vec2f(bitcast<f32>(sourceSegments[sourceBase + 2u]), bitcast<f32>(sourceSegments[sourceBase + 3u]));
  let targetLength = bitcast<f32>(targetSegments[targetBase + 7u]);
  let sourceLength = bitcast<f32>(sourceSegments[sourceBase + 7u]);
  let targetDelta = subtractPosition(targetEnd, targetStart);
  let sourceDelta = subtractPosition(sourceEnd, sourceStart);
  let ignoresDirection = parameters[parametersOffset + 2u] == 1.0;
  if (!directionWithinLimit(sourceDelta, targetDelta, parameters[parametersOffset + 1u], ignoresDirection)) {
    return;
  }
  let targetUnit = targetDelta.xz / targetLength;
  let sourceUnit = sourceDelta.xz / sourceLength;
  let directionCosine = clamp(dot(sourceUnit, targetUnit), -1.0, 1.0);

  let bufferDistance = parameters[parametersOffset];
  if (bufferDistance == 0.0) {
    let firstSign = orientSign(sourceStart, sourceEnd, targetStart);
    let secondSign = orientSign(sourceStart, sourceEnd, targetEnd);
    if (abs(firstSign) == 1 || abs(secondSign) == 1) { return; }
    if (firstSign == 2 || secondSign == 2) {
      atomicStore(&featureUnresolved[featureUnresolvedOffset + targetFeature], 1u);
      return;
    }
  }

  let relativeFirst = subtractPosition(targetStart, sourceStart);
  let relativeSecond = subtractPosition(targetEnd, sourceStart);
  let alongFirst = projectAlong(sourceDelta, relativeFirst);
  let alongSecond = projectAlong(sourceDelta, relativeSecond);
  let startClipped = clipNonnegative(TargetInterval(STATION_ZERO, STATION_ONE), alongFirst, alongSecond);
  var interval = clipNonnegative(startClipped,
    projectAlong(sourceDelta, subtractPosition(sourceEnd, targetStart)),
    projectAlong(sourceDelta, subtractPosition(sourceEnd, targetEnd)));
  if (!stationLess(interval.lower, interval.upper)) { return; }
  var acrossFirst = STATION_ZERO;
  var acrossSecond = STATION_ZERO;
  if (bufferDistance > 0.0) {
    acrossFirst = projectAcross(sourceDelta, relativeFirst);
    acrossSecond = projectAcross(sourceDelta, relativeSecond);
    let scaledBuffer = mul_fp64(vec2f(bufferDistance, 0.0), vec2f(sourceLength, 0.0));
    interval = clipNonnegative(interval, sum_fp64(scaledBuffer, acrossFirst), sum_fp64(scaledBuffer, acrossSecond));
    interval = clipNonnegative(interval, sub_fp64(scaledBuffer, acrossFirst), sub_fp64(scaledBuffer, acrossSecond));
    if (!stationLess(interval.lower, interval.upper)) { return; }
  }

  let squaredSourceLength = projectAlong(sourceDelta, sourceDelta).x;
  let prefix = bitcast<f32>(sourceSegments[sourceBase + 6u]);
  let sourceLineLength = bitcast<f32>(sourceSegments[sourceBase + 5u]);
  let stationFirst = clamp(interpolateStation(alongFirst, alongSecond, interval.lower).x / squaredSourceLength, 0.0, 1.0);
  let stationSecond = clamp(interpolateStation(alongFirst, alongSecond, interval.upper).x / squaredSourceLength, 0.0, 1.0);
  let normalized = clamp((vec2f(prefix) + vec2f(stationFirst, stationSecond) * sourceLength) / sourceLineLength,
    vec2f(0.0), vec2f(1.0));
  let firstDeviation = interpolateStation(acrossFirst, acrossSecond, interval.lower).x / sourceLength;
  let secondDeviation = interpolateStation(acrossFirst, acrossSecond, interval.upper).x / sourceLength;
  let scoreBase = scoresOffset + index * SCORE_WORDS;
  scores[scoreBase] = interval.lower.x;
  scores[scoreBase + 1u] = interval.lower.y;
  scores[scoreBase + 2u] = interval.upper.x;
  scores[scoreBase + 3u] = interval.upper.y;
  scores[scoreBase + 4u] = min(normalized.x, normalized.y);
  scores[scoreBase + 5u] = max(normalized.x, normalized.y);
  scores[scoreBase + 6u] = clamp(firstDeviation, -bufferDistance, bufferDistance);
  scores[scoreBase + 7u] = clamp(secondDeviation, -bufferDistance, bufferDistance);
  scores[scoreBase + 8u] = directionCosine;
  scores[scoreBase + 9u] = targetLength;
  // This is the difference between the source stations, evaluated without cancelling
  // two large stations. The along projection is linear in the target fraction.
  let projectedSpan = mul_fp64(projectAlong(sourceDelta, targetDelta), sub_fp64(interval.upper, interval.lower));
  scores[scoreBase + 10u] = abs(projectedSpan.x) / sourceLength;
  pairKeys[pairKeysOffset + index] = (targetFeature << 16u) | sourceFeature;
`;

export const CONFLATION_FEATURE_TAIL_WGSL = /* wgsl */ `
${CONFLATION_MISSING_WGSL}
fn isFeaturePairTail(row: u32, key: u32) -> bool {
  if (key == NO_MATCH) { return false; }
  if (row + 1u == CANDIDATE_CAPACITY) { return true; }
  return sortedKeys[sortedKeysOffset + row + 1u] != key;
}
`;
