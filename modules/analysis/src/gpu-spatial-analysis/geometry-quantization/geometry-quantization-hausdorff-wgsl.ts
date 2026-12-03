// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GEOMETRY_QUANTIZATION_COORDINATE_LIMIT} from './geometry-quantization-parameters';

/**
 * Continuous directed distance from each source edge to a set of target segments.
 *
 * On a projection regime (nearest to the start, line interior, or end), squared distance
 * to a target is convex quadratic in the source parameter. The maximum of their lower
 * envelope occurs at a domain endpoint, a regime boundary or a crossing of two pieces.
 * Enumerate those events for the bounded feature and take the minimum over the entire
 * opposing boundary at each candidate. Singleton parts are degenerate segments.
 */
export const CONTINUOUS_BOUNDARY_HAUSDORFF_WGSL = /* wgsl */ `
const DISTANCE_SENTINEL: f32 = ${4 * GEOMETRY_QUANTIZATION_COORDINATE_LIMIT}.0;
struct BoundarySegments {
  count: u32,
  segments: array<vec4f, MAXIMUM_FEATURE_VERTICES>
}
struct EdgeProfile {
  endpoints: vec4f,
  tangent: vec2f,
  edgeLength: f32,
  splits: vec2f
}
fn nearestBoundaryDistanceAbove(point: vec2f, boundary: ptr<function, BoundarySegments>,
    threshold: f32) -> f32 {
  var nearest = DISTANCE_SENTINEL;
  for (var segment = 0u; segment < (*boundary).count; segment++) {
    let edge = (*boundary).segments[segment];
    nearest = min(nearest, getPlanarPointSegmentDistance(point, edge.xy, edge.zw));
    // The exact nearest distance cannot improve the caller's maximum once one edge is close.
    if (nearest <= threshold) { break; }
  }
  return nearest;
}
fn getEdgeProfile(edge: vec4f, relativeEdge: vec4f, direction: vec2f) -> EdgeProfile {
  let displacement = edge.zw - edge.xy;
  let scale = max(abs(displacement.x), abs(displacement.y));
  if (scale == 0.0) {
    return EdgeProfile(relativeEdge, vec2f(0.0), 0.0, vec2f(0.0));
  }
  let scaledDirection = displacement / scale;
  let lengthScale = length(scaledDirection);
  let tangent = scaledDirection / lengthScale;
  let edgeLength = scale * lengthScale;
  let slope = dot(direction, tangent);
  var splits = vec2f(0.0);
  if (slope != 0.0) {
    let first = dot(relativeEdge.xy, tangent) / slope;
    let second = dot(relativeEdge.zw, tangent) / slope;
    splits = clamp(vec2f(min(first, second), max(first, second)), vec2f(0.0), vec2f(1.0));
  }
  return EdgeProfile(relativeEdge, tangent, edgeLength, splits);
}
fn distanceRegime(profile: EdgeProfile, point: vec2f) -> u32 {
  if (dot(point - profile.endpoints.xy, profile.tangent) <= 0.0) { return 0u; }
  if (dot(point - profile.endpoints.zw, profile.tangent) >= 0.0) { return 2u; }
  return 1u;
}
fn residualVector(profile: EdgeProfile, regime: u32, point: vec2f) -> vec2f {
  let fromStart = point - profile.endpoints.xy;
  if (regime == 0u) { return fromStart; }
  if (regime == 2u) { return point - profile.endpoints.zw; }
  let normal = vec2f(-profile.tangent.y, profile.tangent.x);
  return vec2f(dot(fromStart, normal), 0.0);
}
fn residualScale(first: vec2f, second: vec2f) -> f32 {
  let magnitude = max(abs(first), abs(second));
  return max(magnitude.x, magnitude.y);
}
fn quadraticRoots(quadratic: f32, linear: f32, constantTerm: f32) -> vec2f {
  if (quadratic == 0.0) {
    if (linear == 0.0) { return vec2f(-1.0); }
    return vec2f(-constantTerm / linear, -1.0);
  }
  let discriminant = linear * linear - 4.0 * quadratic * constantTerm;
  if (discriminant < 0.0) { return vec2f(-1.0); }
  let radical = sqrt(discriminant);
  let numerator = -0.5 * (linear + select(-radical, radical, linear >= 0.0));
  if (numerator == 0.0) { return vec2f(0.0, -1.0); }
  return vec2f(numerator / quadratic, constantTerm / numerator);
}
fn evaluateCrossings(first: EdgeProfile, second: EdgeProfile, direction: vec2f,
    opposing: ptr<function, BoundarySegments>, best: f32) -> f32 {
  let firstBounds = vec4f(0.0, first.splits, 1.0);
  let secondBounds = vec4f(0.0, second.splits, 1.0);
  var maximum = best;
  var firstPiece = 0u;
  var secondPiece = 0u;
  // The two sorted four-boundary lists have at most five nonempty pairwise overlaps.
  while (firstPiece < 3u && secondPiece < 3u) {
    let firstEnd = firstBounds[firstPiece + 1u];
    let secondEnd = secondBounds[secondPiece + 1u];
    let lower = max(firstBounds[firstPiece], secondBounds[secondPiece]);
    let upper = min(firstEnd, secondEnd);
    if (lower < upper) {
      let midpoint = direction * (0.5 * (upper + lower));
      let firstRegime = distanceRegime(first, midpoint);
      let secondRegime = distanceRegime(second, midpoint);
      let lowerPoint = direction * lower;
      let upperPoint = direction * upper;
      let firstStart = residualVector(first, firstRegime, lowerPoint);
      let firstStop = residualVector(first, firstRegime, upperPoint);
      let secondStart = residualVector(second, secondRegime, lowerPoint);
      let secondStop = residualVector(second, secondRegime, upperPoint);
      let scale = max(residualScale(firstStart, firstStop), residualScale(secondStart, secondStop));
      if (scale > 0.0) {
        // Compare squared residuals on the overlap, using a fresh parameter in [0,1].
        let start = firstStart / scale;
        let otherStart = secondStart / scale;
        let change = firstStop / scale - start;
        let otherChange = secondStop / scale - otherStart;
        let startDifference = start - otherStart;
        let changeDifference = change - otherChange;
        let roots = quadraticRoots(
          dot(changeDifference, change + otherChange),
          2.0 * (dot(startDifference, change) + dot(otherStart, changeDifference)),
          dot(startDifference, start + otherStart));
        for (var root = 0u; root < 2u; root++) {
          if (roots[root] > 0.0 && roots[root] < 1.0) {
            let ratio = lower + roots[root] * (upper - lower);
            let point = direction * ratio;
            let distanceToFirst = getPlanarPointSegmentDistance(
              point, first.endpoints.xy, first.endpoints.zw);
            if (distanceToFirst > maximum) {
              maximum = max(maximum, nearestBoundaryDistanceAbove(point, opposing, maximum));
            }
          }
        }
      }
    }
    firstPiece += u32(firstEnd <= secondEnd);
    secondPiece += u32(secondEnd <= firstEnd);
  }
  return maximum;
}
fn edgeDirectedMaximum(edge: vec4f, opposing: ptr<function, BoundarySegments>) -> f32 {
  if (all(edge.xy == edge.zw)) { return nearestBoundaryDistanceAbove(edge.xy, opposing, 0.0); }
  for (var segment = 0u; segment < (*opposing).count; segment++) {
    let other = (*opposing).segments[segment];
    if (all(edge == other) || all(edge == other.zwxy)) { return 0.0; }
  }
  var maximum = max(nearestBoundaryDistanceAbove(edge.xy, opposing, 0.0),
    nearestBoundaryDistanceAbove(edge.zw, opposing, 0.0));
  // Keep evaluation local to the source edge so its interior can be represented even
  // when its world-coordinate endpoints are adjacent float32 values.
  var localBoundary: BoundarySegments;
  localBoundary.count = (*opposing).count;
  var profiles: array<EdgeProfile, MAXIMUM_FEATURE_VERTICES>;
  let direction = edge.zw - edge.xy;
  for (var segment = 0u; segment < localBoundary.count; segment++) {
    let other = (*opposing).segments[segment];
    let shifted = vec4f(other.xy - edge.xy, other.zw - edge.xy);
    localBoundary.segments[segment] = shifted;
    profiles[segment] = getEdgeProfile(other, shifted, direction);
  }
  for (var first = 0u; first < localBoundary.count; first++) {
    let profile = profiles[first];
    for (var split = 0u; split < 2u; split++) {
      let ratio = profile.splits[split];
      if (ratio > 0.0 && ratio < 1.0) {
        maximum = max(maximum, nearestBoundaryDistanceAbove(
          direction * ratio, &localBoundary, maximum));
      }
    }
    for (var second = first + 1u; second < localBoundary.count; second++) {
      maximum = evaluateCrossings(profile, profiles[second], direction, &localBoundary, maximum);
    }
  }
  return maximum;
}
fn measureDirectedError(source: ptr<function, BoundarySegments>,
    opposing: ptr<function, BoundarySegments>) -> f32 {
  var maximum = 0.0;
  for (var segment = 0u; segment < (*source).count; segment++) {
    maximum = max(maximum, edgeDirectedMaximum((*source).segments[segment], opposing));
  }
  return maximum;
}
`;

export const GEOMETRY_READ_BOUNDARY_WGSL = /* wgsl */ `
fn readBoundary(startPart: u32, endPart: u32, decoded: bool,
    boundary: ptr<function, BoundarySegments>) {
  (*boundary).count = 0u;
  for (var part = startPart; part < endPart; part++) {
    let start = readPartOffset(part, decoded);
    let end = readPartOffset(part + 1u, decoded);
    var previous = readVertex(start, decoded);
    if (end == start + 1u) {
      (*boundary).segments[(*boundary).count] = vec4f(previous, previous);
      (*boundary).count++;
    }
    for (var row = start + 1u; row < end; row++) {
      let next = readVertex(row, decoded);
      (*boundary).segments[(*boundary).count] = vec4f(previous, next);
      (*boundary).count++;
      previous = next;
    }
  }
}
`;
