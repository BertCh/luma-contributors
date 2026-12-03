// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {VOXEL_GRID_COMPARISON_WGSL} from '../voxelization-predicates-wgsl';

/** Plane-event DDA in the original float32 scene coordinates. */
export const OCCUPANCY_TRAVERSAL_WGSL = /* wgsl */ `
${VOXEL_GRID_COMPARISON_WGSL}

override MAXIMUM_CELL_VISITS: u32;
const NO_CROSSING_AXIS: u32 = 3u;

struct OccupancyRay {
  start: vec3f,
  endpoint: vec3f,
  gridOrigin: vec3f,
  voxelSize: f32,
  direction: vec3i,
}

fn compareCrossings(ray: OccupancyRay, first: vec2u, second: vec2u) -> i32 {
  if (first.x == second.x) {
    return (i32(first.y) - i32(second.y)) * ray.direction[first.x];
  }
  let axes = vec2u(first.x, second.x);
  let start = vec2f(ray.start[axes.x], ray.start[axes.y]);
  let endpoint = vec2f(ray.endpoint[axes.x], ray.endpoint[axes.y]);
  let origin = vec2f(ray.gridOrigin[axes.x], ray.gridOrigin[axes.y]);
  let planes = vec2f(f32(first.y), f32(second.y));
  // The crossing-time numerator is (plane - start) cross (endpoint - start).
  // The shared orientation evaluates the reversed cross product. Both axes move,
  // so the sign of their direction product accounts for the two denominators.
  let signOrder = ray.direction[axes.x] * ray.direction[axes.y];
  let orientation = orientVoxelGridProjection(start, endpoint, origin, ray.voxelSize, planes);
  return -signOrder * orientation;
}

fn compareRayPlane(ray: OccupancyRay, position: vec3f, crossing: vec2u) -> i32 {
  let axis = crossing.x;
  return compareVoxelPlane(position[axis], ray.gridOrigin[axis], ray.voxelSize, f32(crossing.y));
}

fn getEntryCrossing(ray: OccupancyRay, dimensions: vec3u) -> vec2u {
  var entry = vec2u(NO_CROSSING_AXIS, 0u);
  for (var axis = 0u; axis < 3u; axis++) {
    let direction = ray.direction[axis];
    if (direction == 0) { continue; }
    let crossing = vec2u(axis, select(0u, dimensions[axis], direction < 0));
    if (compareRayPlane(ray, ray.start, crossing) * direction < 0) {
      if (entry.x == NO_CROSSING_AXIS || compareCrossings(ray, crossing, entry) > 0) {
        entry = crossing;
      }
    }
  }
  return entry;
}

// Count the integer planes at or below the point infinitesimally after entry.
// For a negative component, an exact equality belongs to the cell below that plane.
fn getInitialRayCell(ray: OccupancyRay, entry: vec2u, axis: u32, dimension: u32) -> i32 {
  let direction = ray.direction[axis];
  var low = 0u;
  var high = dimension + 1u;
  for (var search = 0u; search < 14u; search++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let plane = vec2u(axis, middle);
    var precedesCell = false;
    if (entry.x == NO_CROSSING_AXIS || direction == 0) {
      let order = compareRayPlane(ray, ray.start, plane);
      precedesCell = order > 0 || (order == 0 && direction >= 0);
    } else {
      let order = compareCrossings(ray, plane, entry);
      precedesCell = select(order > 0, order <= 0, direction > 0);
    }
    if (precedesCell) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return i32(low) - 1;
}

fn isInsideOccupancyGrid(cell: vec3i, dimensions: vec3u) -> bool {
  return all(cell >= vec3i(0)) && all(cell < vec3i(dimensions));
}

fn recordRayEvidence(ray: OccupancyRay, dimensions: vec3u, hitCell: vec3i) {
  // The hit is independent of whether the segment has positive length in the grid:
  // a surface exactly on an entering lower face still belongs to the grid.
  if (isInsideOccupancyGrid(hitCell, dimensions)) {
    let hitWord = 2u * getVolumeIndex(vec3u(hitCell)) + 1u;
    atomicAdd(&evidence[evidenceOffset + hitWord], 1u);
  }

  let entry = getEntryCrossing(ray, dimensions);
  if (entry.x != NO_CROSSING_AXIS &&
      compareRayPlane(ray, ray.endpoint, entry) * ray.direction[entry.x] <= 0) {
    return;
  }
  var cell = vec3i(
    getInitialRayCell(ray, entry, 0u, dimensions.x),
    getInitialRayCell(ray, entry, 1u, dimensions.y),
    getInitialRayCell(ray, entry, 2u, dimensions.z)
  );
  // Each iteration visits a unique in-grid cell and then crosses at least one plane.
  // contract-allow: single-invocation MAXIMUM_CELL_VISITS is width + height + depth - 2,
  // with each axis capped at 8192 and the frame's worst-case visits capped at 33554432.
  for (var visit = 0u; visit < MAXIMUM_CELL_VISITS; visit++) {
    if (!isInsideOccupancyGrid(cell, dimensions) || all(cell == hitCell)) { return; }
    let freeWord = 2u * getVolumeIndex(vec3u(cell));
    atomicAdd(&evidence[evidenceOffset + freeWord], 1u);
    let nextPlanes = vec3u(cell + max(ray.direction, vec3i(0)));
    var exitCrossing = vec2u(NO_CROSSING_AXIS, 0u);
    for (var axis = 0u; axis < 3u; axis++) {
      if (ray.direction[axis] == 0) { continue; }
      let crossing = vec2u(axis, nextPlanes[axis]);
      if (exitCrossing.x == NO_CROSSING_AXIS || compareCrossings(ray, crossing, exitCrossing) < 0) {
        exitCrossing = crossing;
      }
    }
    if (compareRayPlane(ray, ray.endpoint, exitCrossing) * ray.direction[exitCrossing.x] <= 0) {
      return;
    }
    for (var axis = 0u; axis < 3u; axis++) {
      if (ray.direction[axis] == 0) { continue; }
      if (compareCrossings(ray, vec2u(axis, nextPlanes[axis]), exitCrossing) == 0) {
        cell[axis] += ray.direction[axis];
      }
    }
  }
}
`;
