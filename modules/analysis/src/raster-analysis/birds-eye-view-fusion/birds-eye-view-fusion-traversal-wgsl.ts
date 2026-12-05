// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {VOXEL_GRID_COMPARISON_WGSL} from '../voxelization/voxelization-predicates-wgsl';

/** Clips a ray to the ground lattice and the obstacle height band, then walks only XY cells. */
export const BIRDS_EYE_VIEW_TRAVERSAL_WGSL = /* wgsl */ `
${VOXEL_GRID_COMPARISON_WGSL}

const NO_CROSSING: u32 = 4u;

struct GroundPlacement {
  origin: vec2f,
  cellSize: f32,
  minimumHeight: f32,
  maximumHeight: f32,
}

struct GroundRay {
  start: vec3f,
  endpoint: vec3f,
  direction: vec3i,
}

fn getGroundPlacement() -> GroundPlacement {
  return GroundPlacement(
    vec2f(bitcast<f32>(parameters[parametersOffset]), bitcast<f32>(parameters[parametersOffset + 1u])),
    bitcast<f32>(parameters[parametersOffset + 2u]),
    bitcast<f32>(parameters[parametersOffset + 3u]),
    bitcast<f32>(parameters[parametersOffset + 4u])
  );
}

// An event is (axis, grid plane index) for X or Y; IDs 2 and 3 denote the lower and
// upper Z planes with index zero. Both Z planes use their own height as the plane origin.
fn getPlaneOrigin(placement: GroundPlacement, plane: vec2u) -> f32 {
  if (plane.x < 2u) { return placement.origin[plane.x]; }
  return select(placement.minimumHeight, placement.maximumHeight, plane.x == 3u);
}

fn comparePositionToGroundPlane(
  position: vec3f, placement: GroundPlacement, plane: vec2u
) -> i32 {
  return compareVoxelPlane(
    position[min(plane.x, 2u)], getPlaneOrigin(placement, plane), placement.cellSize, f32(plane.y)
  );
}

fn compareGroundCrossings(
  ray: GroundRay, placement: GroundPlacement, first: vec2u, second: vec2u
) -> i32 {
  let firstAxis = min(first.x, 2u);
  let secondAxis = min(second.x, 2u);
  if (firstAxis == secondAxis) {
    if (firstAxis == 2u) { return (i32(first.x) - i32(second.x)) * ray.direction.z; }
    return (i32(first.y) - i32(second.y)) * ray.direction[firstAxis];
  }
  // The time difference has numerator (plane - start) cross (endpoint - start).
  // The shared orientation returns the reversed sign; divide by the signs of both velocities.
  let orientation = orientVoxelGridProjection(
    vec2f(ray.start[firstAxis], ray.start[secondAxis]),
    vec2f(ray.endpoint[firstAxis], ray.endpoint[secondAxis]),
    vec2f(getPlaneOrigin(placement, first), getPlaneOrigin(placement, second)),
    placement.cellSize,
    vec2f(f32(first.y), f32(second.y))
  );
  return -orientation * ray.direction[firstAxis] * ray.direction[secondAxis];
}

struct GroundRayInterval {
  intersects: bool,
  entry: vec2u,
  exit: vec2u,
}

fn clipGroundRay(
  ray: GroundRay, placement: GroundPlacement, dimensions: vec2u
) -> GroundRayInterval {
  let noCrossing = vec2u(NO_CROSSING, 0u);
  var entry = noCrossing;
  var exit = noCrossing;
  for (var axis = 0u; axis < 3u; axis++) {
    var lower = vec2u(2u, 0u);
    var upper = vec2u(3u, 0u);
    if (axis < 2u) {
      lower = vec2u(axis, 0u);
      upper = vec2u(axis, dimensions[axis]);
    }
    let direction = ray.direction[axis];
    if (direction == 0) {
      let lowerSide = comparePositionToGroundPlane(ray.start, placement, lower);
      let upperSide = comparePositionToGroundPlane(ray.start, placement, upper);
      if (lowerSide < 0 || upperSide > 0 || (axis < 2u && upperSide == 0)) {
        return GroundRayInterval(false, noCrossing, noCrossing);
      }
      continue;
    }
    let entering = select(lower, upper, direction < 0);
    let exiting = select(upper, lower, direction < 0);
    if (comparePositionToGroundPlane(ray.endpoint, placement, entering) * direction <= 0 ||
        comparePositionToGroundPlane(ray.start, placement, exiting) * direction >= 0) {
      return GroundRayInterval(false, noCrossing, noCrossing);
    }
    if (comparePositionToGroundPlane(ray.start, placement, entering) * direction < 0 &&
        (entry.x == NO_CROSSING || compareGroundCrossings(ray, placement, entering, entry) > 0)) {
      entry = entering;
    }
    if (comparePositionToGroundPlane(ray.endpoint, placement, exiting) * direction > 0 &&
        (exit.x == NO_CROSSING || compareGroundCrossings(ray, placement, exiting, exit) < 0)) {
      exit = exiting;
    }
  }
  let intersects = entry.x == NO_CROSSING || exit.x == NO_CROSSING ||
    compareGroundCrossings(ray, placement, entry, exit) < 0;
  return GroundRayInterval(intersects, entry, exit);
}

fn getFirstGroundCellAxis(
  ray: GroundRay, placement: GroundPlacement, entry: vec2u, axis: u32, dimension: u32
) -> i32 {
  let direction = ray.direction[axis];
  if (entry.x == NO_CROSSING || direction == 0) {
    return i32(getVoxelThreshold(
      ray.start[axis], placement.origin[axis], placement.cellSize, dimension + 1u,
      0.0, direction >= 0
    )) - 1;
  }
  // Find the cell infinitesimally after entry. On a plane, moving down enters the lower cell.
  var low = 0u;
  var high = dimension + 1u;
  for (var search = 0u; search < 11u; search++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let order = compareGroundCrossings(ray, placement, vec2u(axis, middle), entry);
    if (select(order > 0, order <= 0, direction > 0)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return i32(low) - 1;
}

fn isInsideGroundGrid(cell: vec2i, dimensions: vec2u) -> bool {
  return all(cell >= vec2i(0)) && all(cell < vec2i(dimensions));
}

fn getGroundEvidenceBase(cell: vec2i) -> u32 {
  return evidenceOffset + (u32(cell.x) + GRID_WIDTH * u32(cell.y)) * EVIDENCE_STRIDE;
}

fn recordGroundFreeSpace(
  ray: GroundRay, placement: GroundPlacement, dimensions: vec2u, obstacleCell: vec2i, cameraBit: u32
) {
  let interval = clipGroundRay(ray, placement, dimensions);
  if (!interval.intersects) { return; }
  var cell = vec2i(
    getFirstGroundCellAxis(ray, placement, interval.entry, 0u, dimensions.x),
    getFirstGroundCellAxis(ray, placement, interval.entry, 1u, dimensions.y)
  );
  // Each axis is capped at 1024; the total worst-case frame visits are capped at 268435456.
  // contract-allow: single-invocation MAXIMUM_CELL_VISITS is width + height - 1.
  for (var visit = 0u; visit < MAXIMUM_CELL_VISITS; visit++) {
    if (!isInsideGroundGrid(cell, dimensions) || all(cell == obstacleCell)) { return; }
    let base = getGroundEvidenceBase(cell);
    atomicAdd(&evidence[base + FREE_WORD], 1u);
    atomicOr(&evidence[base + COVERAGE_WORD], cameraBit);

    if (all(ray.direction.xy == vec2i(0))) { return; }
    let planes = vec2u(cell + max(ray.direction.xy, vec2i(0)));
    let horizontal = vec2u(0u, planes.x);
    let vertical = vec2u(1u, planes.y);
    var crossingOrder = 0;
    if (ray.direction.x == 0) {
      crossingOrder = 1;
    } else if (ray.direction.y == 0) {
      crossingOrder = -1;
    } else {
      crossingOrder = compareGroundCrossings(ray, placement, horizontal, vertical);
    }
    let crossing = select(vertical, horizontal, crossingOrder <= 0);
    if (comparePositionToGroundPlane(ray.endpoint, placement, crossing) *
        ray.direction[crossing.x] <= 0 ||
        (interval.exit.x != NO_CROSSING &&
         compareGroundCrossings(ray, placement, interval.exit, crossing) <= 0)) {
      return;
    }
    // Equal crossing times step both axes; corner-only cells receive no vote.
    if (crossingOrder <= 0) { cell.x += ray.direction.x; }
    if (crossingOrder >= 0) { cell.y += ray.direction.y; }
  }
}
`;
