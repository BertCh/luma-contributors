// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_GEOMETRY_WGSL} from '../../analysis-core/kernels/exact-geometry-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CONTINUOUS_BOUNDARY_HAUSDORFF_WGSL} from './geometry-quantization-hausdorff-wgsl';
import {COVERAGE_POSITION_DOMAIN_WGSL} from './geometry-quantization-kernels';
import {GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES} from './geometry-quantization-parameters';

const SOURCE_POSITIONS_WGSL = /* wgsl */ `
fn sourcePoint(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}
`;

const COVERAGE_SOURCE_LINKS_WGSL = /* wgsl */ `
${SOURCE_POSITIONS_WGSL}
const NO_EDGE: u32 = 0xffffffffu;
fn sourceRing(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row]; }
fn sourcePrevious(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 1u]; }
fn sourceNext(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 2u]; }
fn sourceComponent(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 3u]; }
`;

export const COVERAGE_COMPONENT_LINKS_WGSL = COVERAGE_SOURCE_LINKS_WGSL;

const COVERAGE_ROUTES_WGSL = /* wgsl */ `
${COVERAGE_SOURCE_LINKS_WGSL}
const TOPOLOGY_UNCERTIFIED: u32 = 1u;
const MAXIMUM_FEATURE_VERTICES: u32 = ${GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES}u;
fn snappedPoint(row: u32) -> vec2f {
  let word = snappedPositionsOffset + 2u * row;
  return vec2f(snappedPositions[word], snappedPositions[word + 1u]);
}
fn routeNext(row: u32, route: u32) -> u32 {
  if (route == 0u) { return candidateNext[candidateNextOffset + row]; }
  // MIXED_ROUTE
  return sourceNext(row);
}
`;

/** Binds the third successor map only in the combined tile audit. */
export function getCombinedCoverageAuditWGSL(source: string): string {
  return source.replace(
    '// MIXED_ROUTE',
    'if (route == 2u) { return mixedNext[mixedNextOffset + row]; }'
  );
}

export const COVERAGE_KEEP_WGSL = /* wgsl */ `
${COVERAGE_SOURCE_LINKS_WGSL}
override VERTEX_COUNT: u32;

// Keep point contacts and junctions even when the coverage simplifier didn't mark them.
// A coincident row can disappear only along a shared through-chain (same two neighbours).
fn isCoverageJunction(row: u32) -> bool {
  let point = sourcePoint(row);
  let previous = sourcePoint(sourcePrevious(row));
  let following = sourcePoint(sourceNext(row));
  for (var other = 0u; other < VERTEX_COUNT; other++) {
    if (sourceRing(row) == sourceRing(other) || sourceNext(other) == NO_EDGE ||
        any(point != sourcePoint(other))) { continue; }
    let otherPrevious = sourcePoint(sourcePrevious(other));
    let otherFollowing = sourcePoint(sourceNext(other));
    let same = all(previous == otherPrevious) && all(following == otherFollowing);
    let reversed = all(previous == otherFollowing) && all(following == otherPrevious);
    if (!same && !reversed) { return true; }
  }
  return false;
}
`;

export const COVERAGE_SEGMENT_AUDIT_WGSL = /* wgsl */ `
${COVERAGE_ROUTES_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${COVERAGE_POSITION_DOMAIN_WGSL}

fn inEdgeBox(point: vec2f, first: vec2f, second: vec2f) -> bool {
  return all(point >= min(first, second)) && all(point <= max(first, second));
}

// A coincident shortcut is a shared edge only if both source walks used the same edge chain.
fn sameSourceChain(first: u32, firstEnd: u32, second: u32, secondEnd: u32,
    reversed: bool) -> bool {
  var left = first;
  var right = second;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    if (any(sourcePoint(left) != sourcePoint(right))) { return false; }
    if (left == firstEnd || right == secondEnd) {
      return left == firstEnd && right == secondEnd;
    }
    left = sourceNext(left);
    right = select(sourceNext(right), sourcePrevious(right), reversed);
  }
  return false;
}

fn segmentPairIsSafe(first: u32, firstEnd: u32, second: u32, secondEnd: u32) -> bool {
  let firstStartPoint = snappedPoint(first);
  let firstEndPoint = snappedPoint(firstEnd);
  let secondStartPoint = snappedPoint(second);
  let secondEndPoint = snappedPoint(secondEnd);
  if (!isCoveragePosition(firstStartPoint) || !isCoveragePosition(firstEndPoint) ||
      !isCoveragePosition(secondStartPoint) || !isCoveragePosition(secondEndPoint) ||
      all(firstStartPoint == firstEndPoint) || all(secondStartPoint == secondEndPoint)) {
    return false;
  }
  if (first == second) { return true; }
  if (any(max(firstStartPoint, firstEndPoint) < min(secondStartPoint, secondEndPoint)) ||
      any(max(secondStartPoint, secondEndPoint) < min(firstStartPoint, firstEndPoint))) { return true; }

  let firstRows = vec4u(first, first, firstEnd, firstEnd);
  let secondRows = vec4u(second, secondEnd, second, secondEnd);
  var contacts = 0u;
  var contact = 0u;
  for (var corner = 0u; corner < 4u; corner++) {
    let left = firstRows[corner];
    let right = secondRows[corner];
    if (all(snappedPoint(left) == snappedPoint(right))) {
      if (any(sourcePoint(left) != sourcePoint(right))) { return false; }
      if (sourceRing(first) == sourceRing(second) && left != right) { return false; }
      contacts++;
      contact = corner;
    }
  }
  if (contacts == 2u) {
    let reversed = all(firstStartPoint == secondEndPoint);
    return sourceRing(first) != sourceRing(second) && sameSourceChain(first, firstEnd,
      select(second, secondEnd, reversed), select(secondEnd, second, reversed), reversed);
  }

  let exact = exactOrientSigns(4u,
    array<vec2f, 4>(firstStartPoint, firstStartPoint, secondStartPoint, secondStartPoint),
    array<vec2f, 4>(firstEndPoint, firstEndPoint, secondEndPoint, secondEndPoint),
    array<vec2f, 4>(secondStartPoint, secondEndPoint, firstStartPoint, firstEndPoint));
  if (exact.uncertain) { return false; }
  if (contacts == 1u) {
    let left = firstRows[contact];
    let right = secondRows[contact];
    let newSign = select(exact.signs.y, exact.signs.x, right == secondEnd);
    if (newSign == 0) {
      let commonPoint = snappedPoint(left);
      let leftPoint = select(firstStartPoint, firstEndPoint, left == first);
      let rightPoint = select(secondStartPoint, secondEndPoint, right == second);
      if (inEdgeBox(leftPoint, commonPoint, rightPoint) ||
          inEdgeBox(rightPoint, commonPoint, leftPoint)) { return false; }
    }
    return true;
  }
  let signs = exact.signs;
  if (signs.x * signs.y < 0 && signs.z * signs.w < 0) { return false; }
  return !((signs.x == 0 && inEdgeBox(secondStartPoint, firstStartPoint, firstEndPoint)) ||
    (signs.y == 0 && inEdgeBox(secondEndPoint, firstStartPoint, firstEndPoint)) ||
    (signs.z == 0 && inEdgeBox(firstStartPoint, secondStartPoint, secondEndPoint)) ||
    (signs.w == 0 && inEdgeBox(firstEndPoint, secondStartPoint, secondEndPoint)));
}
`;

export const COVERAGE_JUNCTION_AUDIT_WGSL = /* wgsl */ `
${COVERAGE_ROUTES_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}

// Split the circle at the reference ray and its antipode. Use component signs to distinguish
// same-direction and opposite collinear rays without a rounded dot product.
fn angularHalf(point: vec2f, reference: vec2f, ray: vec2f, side: i32) -> i32 {
  if (side != 0) { return i32(side < 0); }
  if (reference.x != point.x) { return i32((reference.x > point.x) != (ray.x > point.x)); }
  return i32((reference.y > point.y) != (ray.y > point.y));
}

fn junctionPairIsSafe(first: u32, firstEnd: u32, second: u32, secondEnd: u32, route: u32) -> bool {
  let leftRows = vec2u(first, firstEnd);
  let rightRows = vec2u(second, secondEnd);
  for (var endpoints = 0u; endpoints < 4u; endpoints++) {
    let leftSide = endpoints / 2u;
    let rightSide = endpoints % 2u;
    let left = leftRows[leftSide];
    let right = rightRows[rightSide];
    if (any(sourcePoint(left) != sourcePoint(right))) { continue; }
    let origin = sourcePoint(left);
    // The lowest retained occurrence's outgoing edge gives every ray pair the same cut.
    var reference = min(left, right);
    for (var row = 0u; row < reference; row++) {
      if (all(sourcePoint(row) == origin) && routeNext(row, route) != NO_EDGE) {
        reference = row;
        break;
      }
    }
    var orders = vec2i(0);
    for (var check = 0u; check < 2u; check++) {
      let source = check == 0u;
      var point = snappedPoint(left);
      var baseline = snappedPoint(routeNext(reference, route));
      var leftRay = snappedPoint(leftRows[1u - leftSide]);
      var rightRay = snappedPoint(rightRows[1u - rightSide]);
      if (source) {
        point = origin;
        baseline = sourcePoint(sourceNext(reference));
        leftRay = sourcePoint(select(sourceNext(left), sourcePrevious(left), leftSide == 1u));
        rightRay = sourcePoint(select(sourceNext(right), sourcePrevious(right), rightSide == 1u));
      }
      let exact = exactOrientSigns(3u,
        array<vec2f, 4>(point, point, point, point),
        array<vec2f, 4>(baseline, baseline, leftRay, leftRay),
        array<vec2f, 4>(leftRay, rightRay, rightRay, rightRay));
      if (exact.uncertain) { return false; }
      let leftHalf = angularHalf(point, baseline, leftRay, exact.signs.x);
      let rightHalf = angularHalf(point, baseline, rightRay, exact.signs.y);
      orders[check] = select(rightHalf - leftHalf, exact.signs.z, leftHalf == rightHalf);
    }
    if (orders.x != orders.y) { return false; }
  }
  return true;
}
`;

const COVERAGE_AUDIT_POINTS_WGSL = /* wgsl */ `
${COVERAGE_ROUTES_WGSL}
fn auditPoint(row: u32, source: bool) -> vec2f {
  if (source) { return sourcePoint(row); }
  return snappedPoint(row);
}

`;

export const COVERAGE_ORIENTATION_AUDIT_WGSL = /* wgsl */ `
${COVERAGE_AUDIT_POINTS_WGSL}
${EXACT_ORIENTATION_WGSL}
// A simple ring's turn at its lexicographically smallest vertex gives its orientation.
// The segment audit independently rejects overlaps, self-intersections and zero-length edges.
fn ringOrientation(first: u32, route: u32, source: bool) -> i32 {
  var smallest = first;
  var previousSmallest = first;
  var row = first;
  var count = 0u;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    let next = routeNext(row, select(route, 1u, source));
    if (next == NO_EDGE) { return 0; }
    let point = auditPoint(next, source);
    let minimum = auditPoint(smallest, source);
    if (point.x < minimum.x || (point.x == minimum.x && point.y < minimum.y) || next == smallest) {
      smallest = next;
      previousSmallest = row;
    }
    count++;
    if (next == first) { break; }
    row = next;
  }
  if (count < 3u) { return 0; }
  let following = routeNext(smallest, select(route, 1u, source));
  return orientSign(auditPoint(previousSmallest, source), auditPoint(smallest, source),
    auditPoint(following, source));
}

`;

export const COVERAGE_CONTAINMENT_AUDIT_WGSL = /* wgsl */ `
${COVERAGE_AUDIT_POINTS_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}

fn ringRelation(probeRow: u32, first: u32, route: u32, source: bool) -> i32 {
  let point = auditPoint(probeRow, source);
  let probe = ExactProbe(point, point, point, EXACT_PROBE_POINT);
  var winding = 0;
  var flags = 0u;
  var row = first;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    let next = routeNext(row, select(route, 1u, source));
    if (next == NO_EDGE) { return 3; }
    let crossing = exactProbeCrossing(probe, auditPoint(row, source), auditPoint(next, source));
    winding += crossing.x;
    flags |= u32(crossing.y);
    if (next == first) { break; }
    row = next;
  }
  if ((flags & EXACT_FLAG_UNCERTAIN) != 0u) { return 3; }
  if ((flags & EXACT_FLAG_BOUNDARY) != 0u) { return 2; }
  return winding;
}
`;

export const COVERAGE_ERROR_AUDIT_WGSL = /* wgsl */ `
${COVERAGE_ROUTES_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${IS_FINITE_VALUE_WGSL}
${CONTINUOUS_BOUNDARY_HAUSDORFF_WGSL}

fn readCoverageBoundary(feature: u32, route: u32, source: bool,
    boundary: ptr<function, BoundarySegments>) {
  (*boundary).count = 0u;
  let firstPart = featureOffsets[featureOffsetsOffset + feature];
  let endPart = featureOffsets[featureOffsetsOffset + feature + 1u];
  let first = partOffsets[partOffsetsOffset + firstPart];
  let end = partOffsets[partOffsetsOffset + endPart];
  for (var row = first; row < end; row++) {
    let following = routeNext(row, select(route, 1u, source));
    if (following != NO_EDGE) {
      var edge = vec4f(snappedPoint(row), snappedPoint(following));
      if (source) { edge = vec4f(sourcePoint(row), sourcePoint(following)); }
      (*boundary).segments[(*boundary).count] = edge;
      (*boundary).count++;
    }
  }
}
`;
