// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  FOOTPRINT_PARAMETER_WGSL,
  GPU_FOOTPRINT_REGULARIZATION_MAXIMUM_VERTICES_PER_FEATURE
} from './footprint-regularization-parameters';
import {FOOTPRINT_TOPOLOGY_WGSL} from './footprint-regularization-topology';

export const FOOTPRINT_REGULARIZATION_WGSL = /* wgsl */ `
const MAXIMUM_STORED_VERTICES: u32 = ${GPU_FOOTPRINT_REGULARIZATION_MAXIMUM_VERTICES_PER_FEATURE}u;
alias FootprintPoints = array<vec2f, MAXIMUM_STORED_VERTICES>;
alias FootprintIndices = array<u32, MAXIMUM_STORED_VERTICES>;
alias FootprintOffsets = array<f32, MAXIMUM_STORED_VERTICES>;

${GUARDED_ATAN2_WGSL}
${IS_FINITE_VALUE_WGSL}
${FOOTPRINT_PARAMETER_WGSL}
${FOOTPRINT_TOPOLOGY_WGSL}

// Leave exponent headroom for differences, lengths and the exact topology predicates.
fn usableCoordinate(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x2f800000u && magnitude <= 0x4e800000u);
}

fn usablePoint(point: vec2f) -> bool {
  return usableCoordinate(point.x) && usableCoordinate(point.y);
}

fn sourcePoint(vertex: u32) -> vec2f {
  let word = sourcePositionsOffset + 2u * vertex;
  return vec2f(bitcast<f32>(sourcePositions[word]), bitcast<f32>(sourcePositions[word + 1u]));
}

// This covers float32 component subtraction, length, division and the final two products
// and sum when comparing unit directions. The coordinate domain keeps squared lengths normal.
const UNIT_DIRECTION_ROUNDING_MARGIN: f32 = 0.000004;

fn alreadyOrthogonal(
  points: ptr<function, FootprintPoints>, nextPoint: ptr<function, FootprintIndices>, storedCount: u32
) -> bool {
  // Use an existing edge as the axis, avoiding translation and trigonometry. This also
  // preserves rotated orthogonal footprints to the resolution of the direction test.
  let axis = normalize((*points)[(*nextPoint)[0]] - (*points)[0]);
  for (var vertex = 0u; vertex < storedCount; vertex++) {
    let following = (*nextPoint)[vertex];
    if (vertex == following) { continue; }
    let direction = normalize((*points)[following] - (*points)[vertex]);
    if (min(abs(dot(axis, direction)), abs(crossProduct(axis, direction))) >
        UNIT_DIRECTION_ROUNDING_MARGIN) { return false; }
  }
  return true;
}

fn conservativeSine(angle: f32) -> f32 {
  // The alternating Taylor series through the negative x^7 term bounds sin from below
  // on [0, pi/4]. One extra margin covers evaluation and one covers the direction test.
  let squared = angle * angle;
  let lower = angle * (1.0 + squared * (-1.0 / 6.0 + squared * (1.0 / 120.0 - squared / 5040.0)));
  return lower - 2.0 * UNIT_DIRECTION_ROUNDING_MARGIN;
}

fn dominantDirection(
  original: ptr<function, FootprintPoints>, nextPoint: ptr<function, FootprintIndices>, shellEnd: u32
) -> vec2f {
  var harmonic = vec2f(0.0);
  var perimeter = 0.0;
  for (var point = 0u; point + 1u < shellEnd; point++) {
    let edge = (*original)[(*nextPoint)[point]] - (*original)[point];
    let edgeLength = length(edge);
    if (edgeLength == 0.0) { return vec2f(0.0); }
    let direction = edge / edgeLength;
    let doubleAngle = vec2f(direction.x * direction.x - direction.y * direction.y,
      2.0 * direction.x * direction.y);
    let quadrupleAngle = vec2f(doubleAngle.x * doubleAngle.x - doubleAngle.y * doubleAngle.y,
      2.0 * doubleAngle.x * doubleAngle.y);
    harmonic += edgeLength * quadrupleAngle;
    perimeter += edgeLength;
  }
  // No stable common orientation when the length-weighted directions cancel.
  if (length(harmonic) <= 0.00001 * perimeter) { return vec2f(0.0); }
  if (harmonic.x > 0.0 && abs(harmonic.y) <= 0.0000001 * harmonic.x) {
    return vec2f(1.0, 0.0);
  }
  let angle = 0.25 * guardedAtan2(harmonic.y, harmonic.x);
  return vec2f(cos(angle), sin(angle));
}

fn fitRing(
  original: ptr<function, FootprintPoints>,
  proposed: ptr<function, FootprintPoints>,
  first: u32,
  end: u32,
  direction: vec2f
) -> bool {
  let origin = (*original)[first];
  let normal = vec2f(-direction.y, direction.x);
  let count = end - first - 1u; // Unique vertices in the explicitly closed ring.
  var localPoints: FootprintPoints;
  var axes: FootprintIndices;
  var intercepts: FootprintOffsets;
  for (var vertex = 0u; vertex < count; vertex++) {
    let delta = (*original)[first + vertex] - origin;
    localPoints[vertex] = vec2f(dot(delta, direction), dot(delta, normal));
  }
  for (var vertex = 0u; vertex < count; vertex++) {
    let delta = abs(localPoints[(vertex + 1u) % count] - localPoints[vertex]);
    if (max(delta.x, delta.y) == 0.0) { return false; }
    axes[vertex] = u32(delta.y > delta.x);
  }

  // Walk cyclic runs from a corner, giving consecutive edges on one axis a common line.
  var startRun = 0u;
  while (startRun < count) {
    if (axes[startRun] != axes[(startRun + count - 1u) % count]) { break; }
    startRun++;
  }
  if (startRun == count) { return false; }
  var walked = 0u;
  while (walked < count) {
    let axis = axes[(startRun + walked) % count];
    let normalAxis = 1u - axis;
    var endRun = walked;
    var weightedIntercept = 0.0;
    var weight = 0.0;
    while (endRun < count) {
      let current = (startRun + endRun) % count;
      if (axes[current] != axis) { break; }
      let startPoint = localPoints[current];
      let endPoint = localPoints[(current + 1u) % count];
      let segmentWeight = abs(endPoint[axis] - startPoint[axis]);
      weightedIntercept += segmentWeight * 0.5 * (startPoint[normalAxis] + endPoint[normalAxis]);
      weight += segmentWeight;
      endRun++;
    }
    let intercept = weightedIntercept / weight;
    for (var edge = walked; edge < endRun; edge++) {
      intercepts[(startRun + edge) % count] = intercept;
    }
    walked = endRun;
  }

  for (var vertex = 0u; vertex < count; vertex++) {
    let previous = (vertex + count - 1u) % count;
    var location = localPoints[vertex];
    location[1u - axes[previous]] = intercepts[previous];
    location[1u - axes[vertex]] = intercepts[vertex];
    (*proposed)[first + vertex] = origin + (location.x * direction + location.y * normal);
    if (!usablePoint((*proposed)[first + vertex])) { return false; }
  }
  (*proposed)[end - 1u] = (*proposed)[first];
  return true;
}

fn matchRingArea(
  points: ptr<function, FootprintPoints>, first: u32, end: u32, originalArea: vec3f
) -> bool {
  let snappedArea = ringArea(points, first, end);
  if (!usableArea(originalArea) || !usableArea(snappedArea) ||
      (originalArea.x > 0.0) != (snappedArea.x > 0.0)) { return false; }
  let scale = sqrt(abs(originalArea.x)) / sqrt(abs(snappedArea.x));
  let origin = (*points)[first];
  var centerOffset = vec2f(0.0);
  for (var point = first; point + 1u < end; point++) {
    centerOffset += (*points)[point] - origin;
  }
  centerOffset /= f32(end - first - 1u);
  for (var point = first; point + 1u < end; point++) {
    let radial = ((*points)[point] - origin) - centerOffset;
    (*points)[point] += (scale - 1.0) * radial;
    if (!usablePoint((*points)[point])) { return false; }
  }
  (*points)[end - 1u] = (*points)[first];
  return true;
}

fn squareFootprint(firstRing: u32, endRing: u32, settings: vec3f) -> bool {
  let firstVertex = ringOffsets[ringOffsetsOffset + firstRing];
  let storedCount = ringBegin(endRing, firstVertex);
  if (storedCount > MAXIMUM_STORED_VERTICES) { return false; }
  var original: FootprintPoints;
  var proposed: FootprintPoints;
  var nextPoint: FootprintIndices;
  for (var ring = firstRing; ring < endRing; ring++) {
    let first = ringBegin(ring, firstVertex);
    let end = ringBegin(ring + 1u, firstVertex);
    if (end - first < 5u) { return false; }
    for (var point = first; point < end; point++) {
      original[point] = sourcePoint(firstVertex + point);
      if (!usablePoint(original[point])) { return false; }
      nextPoint[point] = point + 1u;
    }
    if (any(original[first] != original[end - 1u])) { return false; }
    nextPoint[end - 2u] = first;
    nextPoint[end - 1u] = end - 1u;
  }
  if (!validTopology(&original, &nextPoint, storedCount, firstRing, endRing, firstVertex)) { return false; }
  if (alreadyOrthogonal(&original, &nextPoint, storedCount)) { return false; }
  let direction = dominantDirection(&original, &nextPoint, ringBegin(firstRing + 1u, firstVertex));
  if (all(direction == vec2f(0.0))) { return false; }
  var originalNet = vec3f(0.0);
  var proposedNet = vec3f(0.0);
  for (var ring = firstRing; ring < endRing; ring++) {
    let first = ringBegin(ring, firstVertex);
    let end = ringBegin(ring + 1u, firstVertex);
    if (!fitRing(&original, &proposed, first, end, direction)) { return false; }
    let originalArea = ringArea(&original, first, end);
    if (!matchRingArea(&proposed, first, end, originalArea)) { return false; }
    let proposedArea = ringArea(&proposed, first, end);
    if (!preservesArea(originalArea, proposedArea, settings.z)) { return false; }
    let areaSign = select(-1.0, 1.0, ring == firstRing);
    originalNet += vec3f(areaSign * abs(originalArea.x), originalArea.yz);
    proposedNet += vec3f(areaSign * abs(proposedArea.x), proposedArea.yz);
  }
  originalNet = netAreaError(originalNet, endRing - firstRing);
  proposedNet = netAreaError(proposedNet, endRing - firstRing);
  if (originalNet.x <= 0.0 || proposedNet.x <= 0.0 ||
      !preservesArea(originalNet, proposedNet, settings.z)) { return false; }

  let normal = vec2f(-direction.y, direction.x);
  let maximumSine = conservativeSine(settings.x);
  var changed = false;
  for (var point = 0u; point < storedCount; point++) {
    let displacement = length(proposed[point] - original[point]);
    if (displacement * 1.000002 > settings.y) { return false; }
    changed = changed || any(proposed[point] != original[point]);
    let following = nextPoint[point];
    if (following == point) { continue; }
    let oldEdge = original[following] - original[point];
    let newEdge = proposed[following] - proposed[point];
    let newLength = length(newEdge);
    if (newLength == 0.0) { return false; }
    let newDirection = newEdge / newLength;
    let oldDirection = normalize(oldEdge);
    if (dot(oldDirection, newDirection) <= UNIT_DIRECTION_ROUNDING_MARGIN ||
        abs(crossProduct(oldDirection, newDirection)) > maximumSine ||
        min(abs(dot(newDirection, direction)), abs(dot(newDirection, normal))) > 0.001) {
      return false;
    }
  }
  if (!changed || !validTopology(&proposed, &nextPoint, storedCount, firstRing, endRing, firstVertex)) {
    return false;
  }

  // Commit only after every ring and metric succeeded; the initial word copy is the fallback.
  for (var point = 0u; point < storedCount; point++) {
    let word = resultOffset + 2u * (firstVertex + point);
    result[word] = bitcast<u32>(proposed[point].x);
    result[word + 1u] = bitcast<u32>(proposed[point].y);
  }
  return true;
}
`;
