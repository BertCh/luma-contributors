// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';

// Bounds the quadratic per-ring check and covers every ring in the bounded closing route.
const MAXIMUM_CONVEX_INSET_RING_VERTICES = 1024;

/** Tests whether a convex polygon's inward support lines bound an empty set. @internal */
export const CONVEX_BUFFER_INSET_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
const MAXIMUM_CONVEX_INSET_RING_VERTICES: u32 = ${MAXIMUM_CONVEX_INSET_RING_VERTICES}u;
// In extent-relative units. A slight relaxation leaves near-tangent cases to winding repair.
const INSET_TOLERANCE: f32 = 0.000003814697265625;
// A true inset lies within the original extent. Its coordinate along any unit tangent
// is at most sqrt(2) relative to the first vertex. Leave space for rounded planes.
const INSET_TANGENT_LIMIT: f32 = 4.0;

fn nextInsetRow(row: u32, begin: u32, end: u32) -> u32 {
  return select(row + 1u, begin, row + 1u == end);
}

// Plane convention: dot(plane.xy, point) >= plane.z, in extent-relative coordinates.
fn getInsetPlane(startPoint: vec2f, endPoint: vec2f, origin: vec2f,
    extentScale: f32, radius: f32, winding: i32) -> vec3f {
  let edge = endPoint - startPoint;
  let edgeScale = max(abs(edge.x), abs(edge.y));
  if (!(edgeScale > 0.0) || !isFiniteBits(edgeScale)) { return vec3f(0.0); }
  let direction = normalize(edge / edgeScale);
  let inward = f32(winding) * vec2f(-direction.y, direction.x);
  return vec3f(inward, dot(inward, (startPoint - origin) / extentScale) + radius);
}

fn hasFeasibleInsetLine(plane: vec3f, begin: u32, end: u32, origin: vec2f,
    extentScale: f32, radius: f32, winding: i32, planeRow: u32) -> bool {
  let anchor = plane.xy * (plane.z / dot(plane.xy, plane.xy));
  let tangent = vec2f(-plane.y, plane.x);
  var lower = -INSET_TANGENT_LIMIT;
  var upper = INSET_TANGENT_LIMIT;
  // Along anchor + tangent * t, every other plane gives a lower or upper bound on t.
  for (var row = begin; row < end; row++) {
    if (row == planeRow) { continue; }
    let other = getInsetPlane(readNormalized(row), readNormalized(nextInsetRow(row, begin, end)),
      origin, extentScale, radius, winding);
    let slope = dot(other.xy, tangent);
    let remaining = other.z - dot(other.xy, anchor) - INSET_TOLERANCE;
    if (abs(slope) <= INSET_TOLERANCE) {
      if (remaining > INSET_TANGENT_LIMIT * abs(slope)) { return false; }
      continue;
    }
    let crossing = remaining / slope;
    if (slope > 0.0) { lower = max(lower, crossing); }
    else { upper = min(upper, crossing); }
    if (lower > upper) { return false; }
  }
  return true;
}

fn hasEmptyConvexInset(begin: u32, end: u32, origin: vec2f, extent: vec2f,
    distance: f32, isShell: bool) -> bool {
  let vertexCount = end - begin;
  let extentScale = max(extent.x, extent.y);
  if (vertexCount > MAXIMUM_CONVEX_INSET_RING_VERTICES ||
      !(extentScale > 0.0) || !isFiniteBits(extentScale)) { return false; }
  let radius = abs(distance) / extentScale;
  if (!isFiniteBits(radius)) { return false; }
  if (vertexCount == 3u) {
    // The inradius is twice the area divided by the perimeter.
    let first = (readNormalized(begin + 1u) - origin) / extentScale;
    let second = (readNormalized(begin + 2u) - origin) / extentScale;
    let perimeter = length(first) + length(second) + length(second - first);
    let twiceArea = abs(first.x * second.y - first.y * second.x);
    return radius >= twiceArea / perimeter;
  }
  let relaxedRadius = radius - INSET_TOLERANCE;
  if (!(relaxedRadius > 0.0)) { return false; }
  let winding = select(-1, 1, isShell);
  for (var row = begin; row < end; row++) {
    let next = nextInsetRow(row, begin, end);
    let startPoint = readNormalized(row);
    let endPoint = readNormalized(next);
    let turn = orientSign(startPoint, endPoint, readNormalized(nextInsetRow(next, begin, end)));
    if (turn == 2 || turn * winding < 0 ||
        all(getInsetPlane(startPoint, endPoint, origin, extentScale, relaxedRadius, winding).xy == vec2f(0.0))) {
      return false;
    }
  }
  // A nonempty bounded intersection must touch at least one of its supporting lines.
  for (var row = begin; row < end; row++) {
    let plane = getInsetPlane(readNormalized(row), readNormalized(nextInsetRow(row, begin, end)),
      origin, extentScale, relaxedRadius, winding);
    if (hasFeasibleInsetLine(plane, begin, end, origin, extentScale, relaxedRadius, winding, row)) {
      return false;
    }
  }
  return true;
}
`;
