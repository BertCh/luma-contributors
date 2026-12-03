// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPHERICAL_CONVEX_MAXIMUM_VERTICES,
  GPU_SPHERICAL_CONVEX_MINIMUM_VERTICES
} from '../../analysis-core/contracts/spherical-limits';

/** Shared convexity and open-hemisphere tests using the caller's spherePosition accessor. */
export const SPHERICAL_CONVEX_VALIDATION_WGSL = `
fn sphereUnit(point: vec3f) -> bool {
  let squared = dot(point, point);
  return (bitcast<u32>(squared) & 0x7f800000u) != 0x7f800000u && abs(squared - 1.0) <= 1e-4;
}

fn sphereValid(second: bool, begin: u32, end: u32, positionCount: u32) -> bool {
  if (begin > end || end > positionCount ||
      end - begin < ${GPU_SPHERICAL_CONVEX_MINIMUM_VERTICES}u ||
      end - begin > ${GPU_SPHERICAL_CONVEX_MAXIMUM_VERTICES}u) { return false; }

  var center = vec3f(0.0);
  for (var vertex = begin; vertex < end; vertex++) {
    let point = spherePosition(second, vertex);
    if (!sphereUnit(point)) { return false; }
    center += point;
  }
  if (length(center) <= SPHERICAL_TOLERANCE) { return false; }
  center = normalize(center);

  var normalSum = vec3f(0.0);
  var centerIsPole = true;
  for (var edge = begin; edge < end; edge++) {
    let first = spherePosition(second, edge);
    let next = select(edge + 1u, begin, edge + 1u == end);
    let crossing = cross(first, spherePosition(second, next));
    if (length(crossing) <= SPHERICAL_TOLERANCE) { return false; }
    let normal = normalize(crossing);
    if (dot(normal, center) <= SPHERICAL_TOLERANCE) { return false; }
    let directionTolerance = SPHERICAL_TOLERANCE * length(first);
    for (var vertex = begin; vertex < end; vertex++) {
      let point = spherePosition(second, vertex);
      // The squared-length tolerance allows two vectors of different lengths on the same ray.
      // Divide the cross-product magnitude by both lengths implicitly to compare directions.
      if (vertex > edge && dot(first, point) > 0.0 &&
          length(cross(first, point)) <= directionTolerance * length(point)) {
        return false;
      }
      if (dot(normal, point) < -SPHERICAL_TOLERANCE) { return false; }
    }
    normalSum += normal;
    centerIsPole = centerIsPole && dot(center, first) > SPHERICAL_TOLERANCE;
  }
  if (centerIsPole) { return true; }

  // In exact arithmetic, every inward normal has nonnegative dot product with
  // every vertex. In a strictly convex polygon in an open hemisphere, every
  // vertex is strictly inside some edge halfspace. Their sum is thus a pole
  // candidate. Check its margins explicitly because the side tests allow error.
  if (length(normalSum) <= SPHERICAL_TOLERANCE) { return false; }
  let pole = normalize(normalSum);
  for (var vertex = begin; vertex < end; vertex++) {
    if (dot(pole, spherePosition(second, vertex)) <= SPHERICAL_TOLERANCE) { return false; }
  }
  return true;
}`;
