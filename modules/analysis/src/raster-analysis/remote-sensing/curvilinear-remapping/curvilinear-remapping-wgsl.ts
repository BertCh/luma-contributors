// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';

/** Shared by the bounds and overlap passes. The corner view is a scalar word binding. */
export const CURVILINEAR_QUAD_WGSL = /* wgsl */ `${EXACT_ORIENTATION_WGSL}
fn readQuad(sourceRow: u32) -> array<vec2<f32>, 4> {
  let offset = cornersOffset + 8u * sourceRow;
  return array<vec2<f32>, 4>(
    vec2<f32>(corners[offset], corners[offset + 1u]),
    vec2<f32>(corners[offset + 2u], corners[offset + 3u]),
    vec2<f32>(corners[offset + 4u], corners[offset + 5u]),
    vec2<f32>(corners[offset + 6u], corners[offset + 7u]));
}

struct QuadSplit {
  rotation: u32,
  // -1 or 1 for a valid split, 0 for invalid geometry and 2 for an uncertified split.
  winding: i32,
}

// An interior diagonal divides a cyclic simple quad into two triangles with the same
// orientation. Trying both diagonals also accepts a concave quad, in either winding.
fn splitQuad(quad: array<vec2<f32>, 4>) -> QuadSplit {
  let first = orientSign(quad[0], quad[1], quad[2]);
  let second = orientSign(quad[0], quad[2], quad[3]);
  if (abs(first) == 1 && first == second) {
    return QuadSplit(0u, first);
  }
  let third = orientSign(quad[1], quad[2], quad[3]);
  let fourth = orientSign(quad[1], quad[3], quad[0]);
  if (abs(third) == 1 && third == fourth) {
    return QuadSplit(1u, third);
  }
  return QuadSplit(0u, select(0, 2, any(vec4i(first, second, third, fourth) == vec4i(2))));
}
`;

export const CURVILINEAR_UNIT_CELL_CLIPPING_WGSL = /* wgsl */ `${GET_NAN_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
// For a triangle edge, test the rectangle corner that maximizes the signed inward distance.
// The corner selection only compares original edge coordinates, so there is no rounded
// subtraction or interpolation in this separating-axis test.
fn cellEdgeRelation(
  first: vec2f, second: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> i32 {
  // Keep the relational expressions out of the constructor's comma-separated arguments.
  // A less-than followed by a greater-than there can be parsed as a template list.
  let inwardPointsRight = second.y < first.y;
  let inwardPointsUp = second.x > first.x;
  let reverseWinding = winding < 0;
  let chooseUpper = vec2<bool>(inwardPointsRight != reverseWinding, inwardPointsUp != reverseWinding);
  let corner = select(lower, upper, chooseUpper);
  let side = orientSign(first, second, corner);
  if (side == 2) { return 2; }
  return select(0, 1, side == winding);
}

fn triangleCellRelation(
  first: vec2f, second: vec2f, third: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> i32 {
  if (any(max(first, max(second, third)) <= lower) ||
      any(min(first, min(second, third)) >= upper)) { return 0; }
  let sides = vec3i(
    cellEdgeRelation(first, second, winding, lower, upper),
    cellEdgeRelation(second, third, winding, lower, upper),
    cellEdgeRelation(third, first, winding, lower, upper));
  if (any(sides == vec3i(0))) { return 0; }
  return select(1, 2, any(sides == vec3i(2)));
}

// A half-plane adds at most one vertex to a convex polygon. Starting with a triangle and
// clipping against four sides needs at most seven vertices. On-boundary endpoints are kept
// by the ordinary vertex write, so the intersection write is for strict crossings only.
fn clipCellSide(
  vertices: ptr<function, array<vec2<f32>, 8>>,
  vertexCount: u32,
  axis: u32,
  boundary: f32,
  direction: f32
) -> u32 {
  if (vertexCount == 0u || vertexCount > 8u) { return vertexCount; }
  var clipped: array<vec2<f32>, 8>;
  var clippedCount = 0u;
  var previous = (*vertices)[vertexCount - 1u];
  var previousDistance = direction * (previous[axis] - boundary);
  for (var vertex = 0u; vertex < 8u; vertex++) {
    if (vertex >= vertexCount) { break; }
    let current = (*vertices)[vertex];
    let currentDistance = direction * (current[axis] - boundary);
    if ((previousDistance < 0.0 && currentDistance > 0.0) ||
        (previousDistance > 0.0 && currentDistance < 0.0)) {
      if (clippedCount == 8u) { return 9u; }
      // Interpolate from the endpoint nearer the line, then set the clipped axis exactly.
      let startAtPrevious = abs(previousDistance) <= abs(currentDistance);
      let start = select(current, previous, startAtPrevious);
      let end = select(previous, current, startAtPrevious);
      var crossing = start + (end - start) * ((boundary - start[axis]) / (end[axis] - start[axis]));
      crossing[axis] = boundary;
      clipped[clippedCount] = crossing;
      clippedCount++;
    }
    if (currentDistance >= 0.0) {
      if (clippedCount == 8u) { return 9u; }
      clipped[clippedCount] = current;
      clippedCount++;
    }
    previous = current;
    previousDistance = currentDistance;
  }
  *vertices = clipped;
  return clippedCount;
}

fn getTriangleCellOverlap(
  first: vec2f, second: vec2f, third: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> f32 {
  let relation = triangleCellRelation(first, second, third, winding, lower, upper);
  if (relation == 0) { return 0.0; }
  if (relation == 2) { return getNaN(); }
  var vertices: array<vec2<f32>, 8>;
  vertices[0] = first - lower;
  vertices[1] = second - lower;
  vertices[2] = third - lower;
  var vertexCount = clipCellSide(&vertices, 3u, 0u, 0.0, 1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 0u, 1.0, -1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 1u, 0.0, 1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 1u, 1.0, -1.0);
  if (vertexCount > 8u) { return getNaN(); }
  var twiceArea = 0.0;
  for (var vertex = 2u; vertex < 8u; vertex++) {
    if (vertex >= vertexCount) { break; }
    let determinant = orientExactDeterminant(vertices[0], vertices[vertex - 1u], vertices[vertex]);
    if (!isFiniteBits(determinant)) { return getNaN(); }
    twiceArea += determinant;
  }
  let area = abs(twiceArea) * 0.5;
  if (area < 1.1754943508222875e-38) { return getNaN(); }
  return area;
}

fn getQuadCellWeights(quad: array<vec2f, 4>, lower: vec2f, upper: vec2f) -> vec2f {
  let split = splitQuad(quad);
  if (abs(split.winding) != 1) { return vec2f(getNaN()); }
  let first = quad[split.rotation];
  let second = quad[split.rotation + 1u];
  let third = quad[split.rotation + 2u];
  let fourth = quad[(split.rotation + 3u) % 4u];
  let quadLower = min(min(first, second), min(third, fourth));
  let quadUpper = max(max(first, second), max(third, fourth));
  let contained = all(quadLower >= lower) && all(quadUpper <= upper);
  var clippedArea = 0.0;
  if (!contained) {
    let firstOverlap = getTriangleCellOverlap(first, second, third, split.winding, lower, upper);
    let secondOverlap = getTriangleCellOverlap(first, third, fourth, split.winding, lower, upper);
    if (!isFiniteBits(firstOverlap) || !isFiniteBits(secondOverlap)) { return vec2f(getNaN()); }
    clippedArea = firstOverlap + secondOverlap;
    if (clippedArea == 0.0) { return vec2f(0.0); }
  }

  let firstArea = orientExactDeterminant(first, second, third);
  let secondArea = orientExactDeterminant(first, third, fourth);
  if (!isFiniteBits(firstArea) || !isFiniteBits(secondArea)) { return vec2f(getNaN()); }
  let sourceArea = (abs(firstArea) + abs(secondArea)) * 0.5;
  if (sourceArea < 1.1754943508222875e-38) { return vec2f(getNaN()); }
  if (contained) {
    return vec2f(min(1.0, sourceArea), 1.0);
  }
  let overlap = min(clippedArea, min(1.0, sourceArea));
  return vec2f(overlap, min(1.0, overlap / sourceArea));
}
`;

export const CURVILINEAR_ARITHMETIC_GUARDS_WGSL = /* wgsl */ `
const MAXIMUM_REMAP_FLOAT: f32 = 3.402823466e38;

fn additionIsSafe(first: f32, second: f32) -> bool {
  let signsDiffer = ((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u;
  if (signsDiffer) { return true; }
  let larger = max(abs(first), abs(second));
  let smaller = min(abs(first), abs(second));
  // Above half of MAXIMUM_REMAP_FLOAT the subtraction is exact by Sterbenz's lemma.
  return larger <= MAXIMUM_REMAP_FLOAT * 0.5 || smaller <= MAXIMUM_REMAP_FLOAT - larger;
}

// Reject potentially subnormal products before multiplication. If neither magnitude
// is at most one, a pair of powers with sum of unbiased exponents <= 126 also ensures
// the product stays finite. This envelope deliberately refuses some borderline products.
fn normalProductIsSafe(first: f32, second: f32) -> bool {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return true; }
  let firstExponent = firstMagnitude >> 23u;
  let secondExponent = secondMagnitude >> 23u;
  let exponentSum = firstExponent + secondExponent;
  return min(firstExponent, secondExponent) > 0u && exponentSum >= 128u &&
    (min(firstMagnitude, secondMagnitude) <= 0x3f800000u || exponentSum <= 380u);
}
`;
