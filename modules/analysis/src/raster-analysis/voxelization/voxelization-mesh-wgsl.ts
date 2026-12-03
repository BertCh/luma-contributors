// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {VOLUME_LOCAL_POSITION_WGSL} from './voxelization-kernels';

export function getVolumeTriangleInputWGSL(indexed: boolean, solid: boolean) {
  return /* wgsl */ `
${VOLUME_LOCAL_POSITION_WGSL}
override POSITION_COUNT: u32;
fn getTriangleRows(triangle: u32) -> vec3u {
  ${
    indexed
      ? `let start = indicesOffset + triangle * 3u;
  return vec3u(indices[start], indices[start + 1u], indices[start + 2u]);`
      : 'return vec3u(triangle * 3u) + vec3u(0u, 1u, 2u);'
  }
}
fn loadMeshVertex(vertex: u32) -> LocalVoxelPosition {
  let start = positionsOffset + vertex * 3u;
  let position = vec3f(positions[start], positions[start + 1u], positions[start + 2u]);
  ${solid ? 'return getLocalVoxelPosition(position);' : 'return LocalVoxelPosition(position, isWithinLocalVoxelBounds(position));'}
}
fn storeMeshVertex(vertex: u32, position: vec3f) {
  let start = trianglesOffset + vertex * 3u;
  triangles[start] = position.x;
  triangles[start + 1u] = position.y;
  triangles[start + 2u] = position.z;
}
`;
}

export const TRIANGLE_PLANE_PREDICATES_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
struct Triangle {
  first: vec3f,
  second: vec3f,
  third: vec3f,
}

fn orientVoxelPlane(triangle: Triangle, point: vec3f) -> i32 {
  let first = triangle.first - point;
  let second = triangle.second - point;
  let third = triangle.third - point;
  let positive = second.yzx * third.zxy;
  let negative = second.zxy * third.yzx;
  let determinant = dot(first, positive - negative);
  // With a cleared filter, the threshold is far above any flushed product in the local frame.
  let permanent = dot(abs(first), abs(positive) + abs(negative));
  if (abs(determinant) > max(1.0e-20, 0.000002 * permanent)) {
    return select(-1, 1, determinant > 0.0);
  }

  // det(a-q, b-q, c-q) is det(a,b,c) minus the three determinants replacing a row by q.
  // Evaluate the unshifted products of original float words so that small differences survive.
  var sum: VoxelSum;
  for (var replaced = 0u; replaced < 4u; replaced++) {
    let a = select(triangle.first, point, replaced == 1u);
    let b = select(triangle.second, point, replaced == 2u);
    let c = select(triangle.third, point, replaced == 3u);
    for (var axis = 0u; axis < 3u; axis++) {
      let next = (axis + 1u) % 3u;
      let last = (axis + 2u) % 3u;
      addVoxelProduct(&sum, vec3f(a[axis], b[next], c[last]), replaced != 0u);
      addVoxelProduct(&sum, vec3f(a[axis], b[last], c[next]), replaced == 0u);
    }
  }
  return voxelSumSign(&sum);
}

fn hasTinyCoordinate(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  // Differences of inputs at or above 2^-30 have normal f32 products.
  return (magnitude.x != 0u && magnitude.x < 0x30800000u) ||
    (magnitude.y != 0u && magnitude.y < 0x30800000u);
}

fn orientVoxelProjection(first: vec2f, second: vec2f, point: vec2f) -> i32 {
  if (!hasTinyCoordinate(first) && !hasTinyCoordinate(second) && !hasTinyCoordinate(point)) {
    let side = orientSign(first, second, point);
    if (side != 2) { return side; }
  }
  // Lift a 2D determinant onto z=0 with a unit-height probe below the plane.
  return orientVoxelPlane(Triangle(vec3f(first, 0.0), vec3f(second, 0.0), vec3f(point, 0.0)),
    vec3f(0.0, 0.0, -1.0));
}

fn getVoxelProjection(point: vec3f, axis: u32) -> vec2f {
  return vec2f(point[(axis + 1u) % 3u], point[(axis + 2u) % 3u]);
}
fn getTriangleNormalSigns(triangle: Triangle) -> vec3i {
  var result = vec3i(0);
  for (var axis = 0u; axis < 3u; axis++) {
    result[axis] = orientVoxelProjection(getVoxelProjection(triangle.first, axis),
      getVoxelProjection(triangle.second, axis), getVoxelProjection(triangle.third, axis));
  }
  return result;
}
`;

export const TRIANGLE_LOAD_WGSL = /* wgsl */ `
fn loadMeshVertex(vertex: u32) -> vec3f {
  let start = trianglesOffset + vertex * 3u;
  return vec3f(triangles[start], triangles[start + 1u], triangles[start + 2u]);
}
fn loadMeshTriangle(row: u32) -> Triangle {
  return Triangle(loadMeshVertex(row * 3u), loadMeshVertex(row * 3u + 1u),
    loadMeshVertex(row * 3u + 2u));
}
`;

export const TRIANGLE_SURFACE_BOUNDS_WGSL = /* wgsl */ `
fn isUnitGrid(origin: vec3f, size: f32) -> bool {
  return size == 1.0 && all((bitcast<vec3u>(origin) & vec3u(0x7fffffffu)) == vec3u(0u));
}

fn getSurfaceNormalSigns(triangle: Triangle, unitGrid: bool) -> vec3i {
  if (unitGrid) { return getTriangleNormalSigns(triangle); }
  var result = vec3i(0);
  for (var axis = 0u; axis < 3u; axis++) {
    result[axis] = orientVoxelGridProjection(getVoxelProjection(triangle.first, axis),
      getVoxelProjection(triangle.second, axis), getVoxelProjection(triangle.third, axis),
      0.0, vec2f(0.0));
  }
  return result;
}

// Closed cell range. An extremum on a grid plane includes the cells on both sides.
fn getSurfaceAxisBounds(vertices: vec3f, origin: f32, size: f32, dimension: u32) -> vec2i {
  let minimum = minimumVoxelCoordinate(vertices.x, minimumVoxelCoordinate(vertices.y, vertices.z));
  let maximum = maximumVoxelCoordinate(vertices.x, maximumVoxelCoordinate(vertices.y, vertices.z));
  if (compareVoxelCoordinates(maximum, origin) < 0) { return vec2i(0, -1); }
  if (size == 1.0 && compareVoxelCoordinates(origin, 0.0) == 0) {
    let first = max(i32(ceil(minimum)) - 1, 0);
    let last = min(i32(floor(maximum)), i32(dimension) - 1);
    return vec2i(first, last);
  }
  if (compareVoxelPlane(minimum, origin, size, f32(dimension)) > 0) {
    return vec2i(0, -1);
  }
  let first = getVoxelThreshold(minimum, origin, size, dimension, 0.0, false);
  let end = getVoxelThreshold(maximum, origin, size, dimension, 0.0, true);
  return vec2i(max(i32(first) - 1, 0), i32(end) - 1);
}
`;

export const TRIANGLE_SURFACE_WGSL = /* wgsl */ `
fn orientSurfacePlane(triangle: Triangle, origin: vec3f, size: f32, offset: vec3f, unitGrid: bool) -> i32 {
  if (unitGrid) { return orientVoxelPlane(triangle, offset); }
  // Bound the error from rounding the scene-space query by its displacement times the normal.
  if (all(abs(triangle.first) < vec3f(1.0e10)) && all(abs(triangle.second) < vec3f(1.0e10)) &&
      all(abs(triangle.third) < vec3f(1.0e10)) && all(abs(origin) < vec3f(1.0e10)) && size < 1.0e10) {
    let displacement = size * offset;
    let point = origin + displacement;
    let first = triangle.first - point;
    let second = triangle.second - point;
    let third = triangle.third - point;
    let positive = second.yzx * third.zxy;
    let negative = second.zxy * third.yzx;
    let determinant = dot(first, positive - negative);
    let permanent = dot(abs(first), abs(positive) + abs(negative));
    let pointError = 0.000001 * (abs(origin) + abs(displacement));
    let firstEdge = abs(triangle.second - triangle.first);
    let secondEdge = abs(triangle.third - triangle.first);
    let normalBound = firstEdge.yzx * secondEdge.zxy + firstEdge.zxy * secondEdge.yzx;
    if (abs(determinant) > max(1.0e-8, 0.000002 * permanent + dot(pointError, normalBound))) {
      return select(-1, 1, determinant > 0.0);
    }
  }

  // Subtract the three determinants with one row replaced by the query from det(a,b,c).
  // Rotate the rows cyclically and split the query coordinate into origin and size * integer offset.
  var sum: VoxelSum;
  let first = triangle.first;
  let second = triangle.second;
  let third = triangle.third;
  for (var axis = 0u; axis < 3u; axis++) {
    let next = (axis + 1u) % 3u;
    let last = (axis + 2u) % 3u;
    addVoxelProduct(&sum, vec3f(first[axis], second[next], third[last]), false);
    addVoxelProduct(&sum, vec3f(first[axis], second[last], third[next]), true);
    for (var row = 0u; row < 3u; row++) {
      let left = select(select(second, third, row == 1u), first, row == 2u);
      let right = select(select(third, first, row == 1u), second, row == 2u);
      addVoxelProduct(&sum, vec3f(origin[axis], left[next], right[last]), true);
      addVoxelProduct(&sum, vec3f(origin[axis], left[last], right[next]), false);
      addScaledVoxelProduct(&sum, vec3f(size, left[next], right[last]), u32(offset[axis]), true);
      addScaledVoxelProduct(&sum, vec3f(size, left[last], right[next]), u32(offset[axis]), false);
    }
  }
  return voxelSumSign(&sum);
}

fn orientSurfaceProjection(first: vec2f, second: vec2f, origin: vec2f, size: f32,
    offset: vec2f, unitGrid: bool) -> i32 {
  if (unitGrid) { return orientVoxelProjection(first, second, offset); }
  return orientVoxelGridProjection(first, second, origin, size, offset);
}

// The coordinate axes were checked by the closed AABB candidate range. Test the face normal
// and the triangle edge normals in each coordinate projection, the remaining SAT axes.
fn triangleOverlapsVoxel(triangle: Triangle, normalSigns: vec3i, cell: vec3u, origin: vec3f, size: f32) -> bool {
  let unitGrid = isUnitGrid(origin, size);
  let low = vec3f(cell);
  let high = low + vec3f(1.0);
  let nearCorner = select(high, low, normalSigns >= vec3i(0));
  let farCorner = select(low, high, normalSigns >= vec3i(0));
  if (orientSurfacePlane(triangle, origin, size, nearCorner, unitGrid) < 0 ||
      orientSurfacePlane(triangle, origin, size, farCorner, unitGrid) > 0) {
    return false;
  }

  var vertices = array<vec3f, 3>(triangle.first, triangle.second, triangle.third);
  for (var axis = 0u; axis < 3u; axis++) {
    let faceSign = normalSigns[axis];
    let projectedOrigin = getVoxelProjection(origin, axis);
    let lower = getVoxelProjection(low, axis);
    let upper = getVoxelProjection(high, axis);
    for (var edge = 0u; edge < 3u; edge++) {
      let first = getVoxelProjection(vertices[edge], axis);
      let second = getVoxelProjection(vertices[(edge + 1u) % 3u], axis);
      let falls = compareVoxelCoordinates(second.y, first.y) < 0;
      let risesRight = compareVoxelCoordinates(second.x, first.x) > 0;
      let positiveCorner = vec2f(
        select(lower.x, upper.x, falls),
        select(lower.y, upper.y, risesRight)
      );
      let negativeCorner = vec2f(
        select(upper.x, lower.x, falls),
        select(upper.y, lower.y, risesRight)
      );
      // Only the outward half-space can separate a projected triangle and rectangle.
      // A projection with zero signed area is a segment, so test both sides of its line.
      if (faceSign >= 0 &&
          orientSurfaceProjection(first, second, projectedOrigin, size, positiveCorner, unitGrid) < 0) {
        return false;
      }
      if (faceSign <= 0 &&
          orientSurfaceProjection(first, second, projectedOrigin, size, negativeCorner, unitGrid) > 0) {
        return false;
      }
    }
  }
  return true;
}
`;

export const TRIANGLE_PARITY_WGSL = /* wgsl */ `
fn acceptsProjectedEdge(side: i32, first: vec2f, second: vec2f) -> bool {
  return side > 0 || (side == 0 &&
    (second.y > first.y || (second.y == first.y && second.x < first.x)));
}

// Number of voxel centers in this column strictly below the triangle, or zero on a miss.
fn getCrossedLayerCount(triangle: Triangle, projectedSign: i32, point: vec2f) -> u32 {
  if (projectedSign == 0) { return 0u; }
  let reversed = projectedSign < 0;
  var corners = array<vec2f, 3>(triangle.first.xy,
    select(triangle.second.xy, triangle.third.xy, reversed),
    select(triangle.third.xy, triangle.second.xy, reversed));
  for (var edge = 0u; edge < 3u; edge++) {
    let first = corners[edge];
    let second = corners[(edge + 1u) % 3u];
    if (!acceptsProjectedEdge(orientVoxelProjection(first, second, point), first, second)) {
      return 0u;
    }
  }

  // Compare centers with the plane before an interpolated Z can round onto a center.
  var low = 0u;
  var high = DEPTH;
  for (var iteration = 0u; iteration < 14u; iteration++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let center = vec3f(point, f32(middle) + 0.5);
    if (orientVoxelPlane(triangle, center) * projectedSign > 0) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}
`;
