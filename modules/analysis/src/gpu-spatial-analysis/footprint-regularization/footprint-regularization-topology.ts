// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';

export const FOOTPRINT_TOPOLOGY_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}

fn ringBegin(ring: u32, firstVertex: u32) -> u32 {
  return ringOffsets[ringOffsetsOffset + ring] - firstVertex;
}

fn crossProduct(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}

// Tests the coordinates that will actually be stored. Uncertified predicates reject the proposal.
fn edgesContact(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> bool {
  if (any(max(first, second) < min(third, fourth)) ||
      any(max(third, fourth) < min(first, second))) { return false; }
  let firstSide = orientSign(first, second, third);
  let secondSide = orientSign(first, second, fourth);
  let thirdSide = orientSign(third, fourth, first);
  let fourthSide = orientSign(third, fourth, second);
  return firstSide == 2 || secondSide == 2 || thirdSide == 2 || fourthSide == 2 ||
    (firstSide * secondSide <= 0 && thirdSide * fourthSide <= 0);
}

// The boundary-pair check has already excluded contacts with this probe.
fn containsPoint(
  points: ptr<function, FootprintPoints>, first: u32, end: u32, probe: vec2f
) -> i32 {
  var inside = false;
  // end - 1 is the explicitly repeated first point.
  for (var point = first; point + 1u < end; point++) {
    let startPoint = (*points)[point];
    let endPoint = (*points)[point + 1u];
    if ((startPoint.y > probe.y) != (endPoint.y > probe.y)) {
      let side = orientSign(startPoint, endPoint, probe);
      if (side == 2 || side == 0) { return -1; }
      if ((side > 0) == (endPoint.y > startPoint.y)) { inside = !inside; }
    }
  }
  return i32(inside);
}

fn validTopology(
  points: ptr<function, FootprintPoints>,
  nextPoint: ptr<function, FootprintIndices>,
  storedCount: u32,
  firstRing: u32,
  endRing: u32,
  firstVertex: u32
) -> bool {
  // Each loop is bounded by the 64 stored vertices of this one footprint.
  for (var first = 0u; first < storedCount; first++) {
    let second = (*nextPoint)[first];
    if (second == first) { continue; } // Closing duplicate has no outgoing edge.
    let startPoint = (*points)[first];
    let endPoint = (*points)[second];
    if (all(startPoint == endPoint)) { return false; }
    let following = (*points)[(*nextPoint)[second]];
    let turn = orientSign(startPoint, endPoint, following);
    if (turn == 2) { return false; }
    if (turn == 0) {
      let useHorizontal = startPoint.x != endPoint.x;
      let before = select(startPoint.y, startPoint.x, useHorizontal);
      let middle = select(endPoint.y, endPoint.x, useHorizontal);
      let after = select(following.y, following.x, useHorizontal);
      if ((before < middle) == (after < middle)) { return false; }
    }
    for (var third = first + 1u; third < storedCount; third++) {
      let fourth = (*nextPoint)[third];
      if (third == fourth || second == third || fourth == first) { continue; }
      if (edgesContact(startPoint, endPoint, (*points)[third], (*points)[fourth])) {
        return false;
      }
    }
  }

  let shellEnd = ringBegin(firstRing + 1u, firstVertex);
  for (var hole = firstRing + 1u; hole < endRing; hole++) {
    let startHole = ringBegin(hole, firstVertex);
    let endHole = ringBegin(hole + 1u, firstVertex);
    if (containsPoint(points, 0u, shellEnd, (*points)[startHole]) != 1) { return false; }
    for (var other = hole + 1u; other < endRing; other++) {
      let startOther = ringBegin(other, firstVertex);
      let endOther = ringBegin(other + 1u, firstVertex);
      if (containsPoint(points, startHole, endHole, (*points)[startOther]) != 0 ||
          containsPoint(points, startOther, endOther, (*points)[startHole]) != 0) {
        return false;
      }
    }
  }
  return true;
}

// One float32 relative ulp, allowing for determinant truncation toward zero. This also
// bounds the relative error of a single rounding of any normal sum.
const AREA_RELATIVE_ULP: f32 = 0.00000011920928955078125;
const AREA_MINIMUM_ERROR: f32 = 1.1754943508222875e-38;

// Returns twice the signed area, the sum of absolute fan terms and an absolute error bound.
// Each exact determinant can lose one ulp in conversion, and there is at most one addition
// per term. Four further ulps cover rounding of the magnitude sum and error calculation
// for at most 64 terms. Keep the error normal even at the bottom of the coordinate range.
fn ringArea(points: ptr<function, FootprintPoints>, first: u32, end: u32) -> vec3f {
  let origin = (*points)[first];
  var area = vec2f(0.0);
  for (var point = first + 1u; point + 2u < end; point++) {
    let term = orientExactDeterminant(origin, (*points)[point], (*points)[point + 1u]);
    if (!isFiniteValue(term)) { return vec3f(0.0, -1.0, 0.0); }
    area += vec2f(term, abs(term));
  }
  let termCount = end - first - 3u;
  let error = max(AREA_MINIMUM_ERROR, (f32(termCount) + 4.0) * AREA_RELATIVE_ULP * area.y);
  return vec3f(area, error);
}

fn netAreaError(area: vec3f, ringCount: u32) -> vec3f {
  // Ring bounds sum in z. Add the rounding error of the signed shell-minus-holes sum,
  // with two extra ulps for the arithmetic used to combine the bounds.
  let additionError = (f32(ringCount) + 2.0) * AREA_RELATIVE_ULP * area.y;
  return vec3f(area.xy, area.z + additionError);
}

fn usableArea(area: vec3f) -> bool {
  return area.y >= 0.0 && abs(area.x) > area.z;
}

fn preservesArea(original: vec3f, proposed: vec3f, tolerance: f32) -> bool {
  let change = abs(original.x - proposed.x) + original.z + proposed.z;
  return usableArea(original) && usableArea(proposed) && (original.x > 0.0) == (proposed.x > 0.0) &&
    change <= tolerance * (abs(original.x) - original.z) * 0.999999;
}
`;
