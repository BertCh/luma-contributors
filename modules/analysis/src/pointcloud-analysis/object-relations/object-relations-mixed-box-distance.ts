// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact feature search in real arithmetic for boxes that do not share their gravity frame. */
export const OBJECT_RELATIONS_MIXED_BOX_DISTANCE_WGSL = /* wgsl */ `
fn separatesBoxes(firstAxes: mat3x3f, secondAxes: mat3x3f, firstHalfSize: vec3f,
    secondHalfSize: vec3f, delta: vec3f, axis: vec3f) -> bool {
  let firstRadius = dot(abs(transpose(firstAxes) * axis), firstHalfSize);
  let secondRadius = dot(abs(transpose(secondAxes) * axis), secondHalfSize);
  return abs(dot(delta, axis)) > firstRadius + secondRadius;
}

fn boxesIntersect(firstAxes: mat3x3f, secondAxes: mat3x3f, firstHalfSize: vec3f,
    secondHalfSize: vec3f, delta: vec3f) -> bool {
  for (var firstAxis = 0u; firstAxis < 3u; firstAxis++) {
    if (separatesBoxes(firstAxes, secondAxes, firstHalfSize, secondHalfSize, delta, firstAxes[firstAxis]) ||
        separatesBoxes(firstAxes, secondAxes, firstHalfSize, secondHalfSize, delta, secondAxes[firstAxis])) {
      return false;
    }
    // The cross-axis needs no normalization. A zero axis cannot strictly separate the boxes.
    for (var secondAxis = 0u; secondAxis < 3u; secondAxis++) {
      if (separatesBoxes(firstAxes, secondAxes, firstHalfSize, secondHalfSize, delta,
          cross(firstAxes[firstAxis], secondAxes[secondAxis]))) { return false; }
    }
  }
  return true;
}

fn getCornerSigns(corner: u32) -> vec3f {
  return vec3f(select(-1.0, 1.0, (corner & 1u) != 0u),
    select(-1.0, 1.0, (corner & 2u) != 0u), select(-1.0, 1.0, (corner & 4u) != 0u));
}

fn getPointBoxSquaredDistance(point: vec3f, axes: mat3x3f, halfSize: vec3f) -> f32 {
  let excess = max(abs(transpose(axes) * point) - halfSize, vec3f(0.0));
  return dot(excess, excess);
}

fn getEdgeCenter(axes: mat3x3f, halfSize: vec3f, direction: u32, edge: u32) -> vec3f {
  let firstSide = (direction + 1u) % 3u;
  let secondSide = (direction + 2u) % 3u;
  let firstSign = select(-1.0, 1.0, (edge & 1u) != 0u);
  let secondSign = select(-1.0, 1.0, (edge & 2u) != 0u);
  return firstSign * halfSize[firstSide] * axes[firstSide] +
    secondSign * halfSize[secondSide] * axes[secondSide];
}

fn getMixedBoxDistance(first: ObjectBox, second: ObjectBox) -> f32 {
  let firstAxes = getBoxAxes(first);
  let secondAxes = getBoxAxes(second);
  let delta = second.center - first.center;
  if (boxesIntersect(firstAxes, secondAxes, first.halfSize, second.halfSize, delta)) { return 0.0; }

  var minimumSquared = 3.402823e38;
  // Vertex/solid candidates include vertex/face, vertex/edge and endpoint minima.
  for (var corner = 0u; corner < 8u; corner++) {
    let signs = getCornerSigns(corner);
    let firstPoint = firstAxes * (signs * first.halfSize);
    let secondPoint = secondAxes * (signs * second.halfSize);
    minimumSquared = min(minimumSquared, getPointBoxSquaredDistance(firstPoint - delta, secondAxes, second.halfSize));
    minimumSquared = min(minimumSquared, getPointBoxSquaredDistance(secondPoint + delta, firstAxes, first.halfSize));
  }
  // Remaining minima are interior/interior edge pairs. Parallel edges have an endpoint witness.
  for (var firstIndex = 0u; firstIndex < 3u; firstIndex++) {
    let firstAxis = firstAxes[firstIndex];
    for (var secondIndex = 0u; secondIndex < 3u; secondIndex++) {
      let secondAxis = secondAxes[secondIndex];
      let normal = cross(firstAxis, secondAxis);
      let denominator = dot(normal, normal);
      if (denominator == 0.0) { continue; }
      for (var firstEdge = 0u; firstEdge < 4u; firstEdge++) {
        let firstCenter = getEdgeCenter(firstAxes, first.halfSize, firstIndex, firstEdge);
        for (var secondEdge = 0u; secondEdge < 4u; secondEdge++) {
          let secondCenter = getEdgeCenter(secondAxes, second.halfSize, secondIndex, secondEdge);
          let edgeDelta = delta + (secondCenter - firstCenter);
          let firstNumerator = dot(cross(edgeDelta, secondAxis), normal);
          let secondNumerator = dot(cross(edgeDelta, firstAxis), normal);
          // Check the segment bounds before division, including for almost parallel lines.
          if (abs(firstNumerator) <= first.halfSize[firstIndex] * denominator &&
              abs(secondNumerator) <= second.halfSize[secondIndex] * denominator) {
            let residual = (firstNumerator / denominator) * firstAxis -
              (secondNumerator / denominator) * secondAxis - edgeDelta;
            minimumSquared = min(minimumSquared, dot(residual, residual));
          }
        }
      }
    }
  }
  return sqrt(minimumSquared);
}
`;
