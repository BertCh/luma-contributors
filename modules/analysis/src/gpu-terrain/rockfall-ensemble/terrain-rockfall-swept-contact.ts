// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getRockfallSegmentWalkWGSL} from './terrain-rockfall-segments';

// The appended state holds one exhaustion flag, then six words per realization:
// terrain XYZ, attempted-slot seconds, contact energy, and completed attempt slots.
export const ROCKFALL_SWEEP_HEADER_WORDS = 1;
export const ROCKFALL_SWEEP_ROW_WORDS = 6;
export const ROCKFALL_SWEPT_CONTACT_OUTCOME_WGSL = 'const SWEPT_CONTACT: u32 = 7u;';

export const ROCKFALL_SWEEP_WGSL = /* wgsl */ `
override MAXIMUM_SWEEP_ITERATIONS: u32;
${ROCKFALL_SWEPT_CONTACT_OUTCOME_WGSL}
const NO_CONTACT_TIME: f32 = 2.0;
// Allow a few f32 rounding units at a tangent discriminant. Clamp only the root.
const SWEEP_TANGENCY_ROUNDING: f32 = 0.00000095367431640625;

struct SweepHit {
  time: f32,
  point: vec3f,
}

struct SweptWalkResult {
  outcome: u32,
  cell: u32,
  verifiedTime: f32,
  hit: SweepHit,
}

struct SweepCenters {
  first: vec3f,
  last: vec3f,
}

fn noContact() -> SweepHit {
  return SweepHit(NO_CONTACT_TIME, vec3f(0.0));
}

fn noSweptContact(outcome: u32, cell: u32, verifiedTime: f32) -> SweptWalkResult {
  return SweptWalkResult(outcome, cell, verifiedTime, noContact());
}

// Anchor interpolation at the nearer endpoint. A small final clearance must not
// be reconstructed by cancelling a long rounded displacement against the start.
fn sweepPosition(centers: SweepCenters, time: f32) -> vec3f {
  if (time <= 0.5) { return centers.first + time * (centers.last - centers.first); }
  return centers.last + (1.0 - time) * (centers.first - centers.last);
}

// First intersection of the moving offset with a ball at the origin. In the
// edge case both vectors have already been projected perpendicular to the edge.
fn sweepRadiusEntry(firstOffset: vec3f, lastOffset: vec3f, radiusSquared: f32) -> f32 {
  if (dot(firstOffset, firstOffset) <= radiusSquared * (1.0 + SWEEP_TANGENCY_ROUNDING)) { return 0.0; }
  let movement = lastOffset - firstOffset;
  let speed = length(movement);
  if (speed == 0.0) { return NO_CONTACT_TIME; }
  let direction = movement / speed;
  let closestDistance = -dot(firstOffset, direction);
  if (closestDistance <= 0.0) { return NO_CONTACT_TIME; }
  let perpendicular = firstOffset + closestDistance * direction;
  let halfChordSquared = radiusSquared - dot(perpendicular, perpendicular);
  if (halfChordSquared < -radiusSquared * SWEEP_TANGENCY_ROUNDING) { return NO_CONTACT_TIME; }
  // Avoid subtracting almost equal squared distances to compute the discriminant.
  let time = max(0.0, closestDistance - sqrt(max(0.0, halfChordSquared))) / speed;
  if (time >= 1.0) {
    return select(NO_CONTACT_TIME, 1.0, dot(lastOffset, lastOffset) <= radiusSquared);
  }
  return time;
}

fn sweepVertex(vertex: vec3f, centers: SweepCenters, radiusSquared: f32, best: SweepHit) -> SweepHit {
  let time = sweepRadiusEntry(centers.first - vertex, centers.last - vertex, radiusSquared);
  if (time <= 1.0 && time < best.time) { return SweepHit(time, vertex); }
  return best;
}

fn sweepEdge(first: vec3f, edge: vec3f, centers: SweepCenters, radiusSquared: f32, best: SweepHit) -> SweepHit {
  let edgeLength = length(edge);
  let direction = edge / edgeLength;
  let firstOffset = centers.first - first;
  let lastOffset = centers.last - first;
  let time = sweepRadiusEntry(
    firstOffset - dot(firstOffset, direction) * direction,
    lastOffset - dot(lastOffset, direction) * direction,
    radiusSquared
  );
  if (time <= 1.0 && time < best.time) {
    let alongEdge = dot(sweepPosition(centers, time) - first, direction);
    if (alongEdge >= 0.0 && alongEdge <= edgeLength) {
      return SweepHit(time, first + alongEdge * direction);
    }
  }
  return best;
}

fn sweepFace(
  firstEdge: vec3f, secondEdge: vec3f, diagonalEdge: vec3f, centers: SweepCenters, radius: f32
) -> SweepHit {
  let normal = normalize(cross(firstEdge, secondEdge));
  let initialDistance = dot(centers.first, normal);
  var time = 0.0;
  var distanceAtHit = initialDistance;
  if (abs(initialDistance) > radius) {
    let side = select(-1.0, 1.0, initialDistance > 0.0);
    // Measure signed clearances independently at both endpoints before finding the root.
    let firstGap = abs(initialDistance) - radius;
    let lastGap = side * dot(centers.last, normal) - radius;
    if (lastGap > 0.0) { return noContact(); }
    time = firstGap / (firstGap - lastGap);
    distanceAtHit = side * radius;
  }
  let projection = sweepPosition(centers, time) - distanceAtHit * normal;
  if (dot(cross(firstEdge, projection), normal) >= 0.0 &&
      dot(cross(secondEdge, projection - firstEdge), normal) >= 0.0 &&
      dot(cross(-diagonalEdge, projection - diagonalEdge), normal) >= 0.0) {
    return SweepHit(time, projection);
  }
  return noContact();
}

fn sweepTriangle(quad: vec2i, columnSide: bool, worldCenters: SweepCenters, radius: f32) -> SweepHit {
  let firstIndex = terrainIndex(quad);
  let secondIndex = firstIndex + select(GRID_WIDTH, 1u, columnSide);
  let thirdIndex = firstIndex + GRID_WIDTH + 1u;
  if (!hasElevation(firstIndex) || !hasElevation(secondIndex) || !hasElevation(thirdIndex)) {
    return noContact();
  }
  let firstHeight = elevationAt(firstIndex);
  let secondHeight = elevationAt(secondIndex);
  let thirdHeight = elevationAt(thirdIndex);
  let lowest = min(firstHeight, min(secondHeight, thirdHeight));
  let highest = max(firstHeight, max(secondHeight, thirdHeight));
  if (min(worldCenters.first.z - highest, worldCenters.last.z - highest) > radius ||
      min(lowest - worldCenters.first.z, lowest - worldCenters.last.z) > radius) { return noContact(); }

  // Measure both centers from the same triangle vertex and form edges directly from the affine.
  let origin = vec3f(worldOffset(vec2f(quad)), firstHeight);
  let centers = SweepCenters(worldCenters.first - origin, worldCenters.last - origin);
  let middleStep = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), columnSide);
  let firstEdge = vec3f(worldOffset(middleStep), secondHeight - firstHeight);
  let secondEdge = vec3f(worldOffset(vec2f(1.0) - middleStep), thirdHeight - secondHeight);
  let diagonalEdge = vec3f(worldOffset(vec2f(1.0)), thirdHeight - firstHeight);
  let radiusSquared = radius * radius;

  // The sphere-offset triangle consists of a face slab, three edge cylinders
  // and three vertex balls. Keep the earliest entry, including tangent roots.
  var best = sweepFace(firstEdge, secondEdge, diagonalEdge, centers, radius);
  best = sweepEdge(vec3f(0.0), firstEdge, centers, radiusSquared, best);
  best = sweepEdge(firstEdge, secondEdge, centers, radiusSquared, best);
  best = sweepEdge(diagonalEdge, -diagonalEdge, centers, radiusSquared, best);
  best = sweepVertex(vec3f(0.0), centers, radiusSquared, best);
  best = sweepVertex(firstEdge, centers, radiusSquared, best);
  best = sweepVertex(diagonalEdge, centers, radiusSquared, best);
  if (best.time <= 1.0) { best.point += origin; }
  return best;
}

fn sweepPiece(
  segment: Segment, worldFirst: vec3f, worldLast: vec3f, firstTime: f32, lastTime: f32, cell: u32
) -> SweptWalkResult {
  let checked = walkPiece(segment, firstTime, lastTime, 0u, cell, false);
  // An exit or gap excludes the open interval. Its starting point is still included,
  // so a sphere already touching a boundary face can report contact at that time.
  let observationEnds = checked.outcome == EXITED || checked.outcome == MISSING_TERRAIN;
  let endTime = select(lastTime, firstTime, observationEnds);
  let middleTime = (firstTime + endTime) * 0.5;
  let base = vec2i(floor(segment.first.xy + segment.delta.xy * middleTime));
  let worldPath = SweepCenters(worldFirst, worldLast);
  let centers = SweepCenters(sweepPosition(worldPath, firstTime), sweepPosition(worldPath, endTime));
  let radius = parameters[parametersOffset + 10u];
  var best = noContact();
  // Each piece lies within one quad. The metric radius reaches less than one
  // grid line in either inverse-affine coordinate. One extra quad on each side
  // covers the admitted inverse-transform error near an integer boundary.
  for (var row = -2; row <= 2; row++) {
    for (var column = -2; column <= 2; column++) {
      let quad = base + vec2i(column, row);
      if (!quadInGrid(quad)) { continue; }
      let columnFace = sweepTriangle(quad, true, centers, radius);
      if (columnFace.time < best.time) { best = columnFace; }
      let rowFace = sweepTriangle(quad, false, centers, radius);
      if (rowFace.time < best.time) { best = rowFace; }
    }
  }
  if (best.time <= 1.0) {
    let time = clamp(firstTime + (endTime - firstTime) * best.time, firstTime, endTime);
    return SweptWalkResult(SWEPT_CONTACT, checked.cell, time, SweepHit(time, best.point));
  }
  let verifiedTime = select(firstTime, endTime, checked.outcome == IN_PROGRESS);
  return noSweptContact(checked.outcome, checked.cell, verifiedTime);
}

${getRockfallSegmentWalkWGSL('swept')}
`;
