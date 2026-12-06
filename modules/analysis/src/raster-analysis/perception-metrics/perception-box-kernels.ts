// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO} from './perception-metrics-parameters';
import {METRIC_PAIR_WGSL} from './perception-metric-precision-wgsl';

export const BOX_VALIDITY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn validMetricBox(centerYaw: vec4f, size: vec3f) -> bool {
  return isFiniteValue(centerYaw.x) && isFiniteValue(centerYaw.y) &&
    isFiniteValue(centerYaw.z) && isFiniteValue(centerYaw.w) &&
    isFiniteValue(size.x) && isFiniteValue(size.y) && isFiniteValue(size.z) &&
    all(size > vec3f(0.0)) &&
    max(size.x, size.y) <= min(size.x, size.y) * ${getWGSLFloatLiteral(MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO)};
}`;

export const BOX_INTERSECTION_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${BOX_VALIDITY_WGSL}
${METRIC_PAIR_WGSL}

struct Footprint {
  // A rectangle clipped by four half planes has at most eight cyclic vertices.
  vertices: array<vec2f, 8>,
  count: u32,
}

fn clipFootprint(footprint: Footprint, axis: u32, signValue: f32, limit: f32) -> Footprint {
  var clipped: Footprint;
  if (footprint.count == 0u) { return clipped; }
  var vertices = footprint.vertices;
  var previous = vertices[footprint.count - 1u];
  var previousDistance = limit - signValue * previous[axis];
  for (var vertex = 0u; vertex < footprint.count; vertex++) {
    let current = vertices[vertex];
    let currentDistance = limit - signValue * current[axis];
    // A boundary endpoint is emitted by the ordinary inside rule. Emit an extra
    // crossing only for opposite strict signs, preventing duplicated endpoints.
    if ((previousDistance > 0.0 && currentDistance < 0.0) ||
        (previousDistance < 0.0 && currentDistance > 0.0)) {
      let fraction = previousDistance / (previousDistance - currentDistance);
      var crossing = previous + fraction * (current - previous);
      crossing[axis] = signValue * limit;
      if (clipped.count < 8u) {
        clipped.vertices[clipped.count] = crossing;
        clipped.count++;
      }
    }
    if (currentDistance >= 0.0 && clipped.count < 8u) {
      clipped.vertices[clipped.count] = current;
      clipped.count++;
    }
    previous = current;
    previousDistance = currentDistance;
  }
  return clipped;
}

fn footprintArea(footprint: Footprint) -> f32 {
  if (footprint.count < 3u) { return 0.0; }
  var vertices = footprint.vertices;
  let origin = vertices[0];
  var doubleArea = 0.0;
  for (var vertex = 1u; vertex + 1u < footprint.count; vertex++) {
    let first = vertices[vertex] - origin;
    let second = vertices[vertex + 1u] - origin;
    doubleArea += first.x * second.y - first.y * second.x;
  }
  return abs(doubleArea) * 0.5;
}

fn normalizedCenterDifference(first: f32, second: f32, units: f32) -> f32 {
  let difference = first - second;
  if (isFiniteValue(difference)) { return difference / units; }
  return first / units - second / units;
}

// The common footprint cancels. Preserve the low terms of the interval
// lengths through the volume quotient so independently rounded operands
// cannot move the result across an AP threshold.
fn coincidentFootprintIoU(firstZ: f32, firstHeight: f32, secondZ: f32, secondHeight: f32) -> f32 {
  let verticalDifference = firstZ - secondZ;
  let largestHeight = max(firstHeight, secondHeight);
  if (!isFiniteValue(verticalDifference) || abs(verticalDifference) > largestHeight) { return 0.0; }
  // Normalize by an exact power of two. Clamp its exponent so the factor
  // remains normal even when both heights are at the ends of the f32 range.
  let heightExponent = clamp(bitcast<u32>(largestHeight) >> 23u, 2u, 252u);
  let scale = bitcast<f32>((254u - heightExponent) << 23u);
  let heights = vec2f(firstHeight, secondHeight) * scale;
  let separation = addMetricPairs(vec2f(firstZ, 0.0), vec2f(-secondZ, 0.0)) *
    select(-scale, scale, verticalDifference >= 0.0);
  let halfSum = addMetricPairs(vec2f(0.5 * heights.x, 0.0), vec2f(0.5 * heights.y, 0.0));
  var intersection = addMetricPairs(halfSum, -separation);
  if (intersection.x <= 0.0) { return 0.0; }
  let smallerHeight = min(heights.x, heights.y);
  if (intersection.x > smallerHeight || (intersection.x == smallerHeight && intersection.y > 0.0)) {
    intersection = vec2f(smallerHeight, 0.0);
  }
  let unionHeight = addMetricPairs(2.0 * halfSum, -intersection);
  let quotient = intersection.x / unionHeight.x;
  let product = addMetricPairs(metricProduct(quotient, unionHeight.x), vec2f(quotient * unionHeight.y, 0.0));
  let residual = addMetricPairs(intersection, -product);
  return clamp(quotient + residual.x / unionHeight.x, 0.0, 1.0);
}

fn metricBoxIoU(
  predictionCenter: vec4f, predictionSize: vec3f, referenceCenter: vec4f, referenceSize: vec3f
) -> f32 {
  if (all(predictionCenter == referenceCenter) && all(predictionSize == referenceSize)) { return 1.0; }
  if (all(predictionCenter.xy == referenceCenter.xy) &&
      predictionCenter.w == referenceCenter.w && all(predictionSize.xy == referenceSize.xy)) {
    return coincidentFootprintIoU(predictionCenter.z, predictionSize.z, referenceCenter.z, referenceSize.z);
  }
  // A common horizontal scale preserves yaw, and an independent vertical scale
  // cancels out of the volume ratio. Subtract centers before applying either scale.
  let horizontalUnits = max(max(predictionSize.x, predictionSize.y), max(referenceSize.x, referenceSize.y));
  let verticalUnits = max(predictionSize.z, referenceSize.z);
  let units = vec3f(horizontalUnits, horizontalUnits, verticalUnits);
  let predicted = predictionSize / units;
  let expected = referenceSize / units;
  let delta = vec3f(
    normalizedCenterDifference(predictionCenter.x, referenceCenter.x, horizontalUnits),
    normalizedCenterDifference(predictionCenter.y, referenceCenter.y, horizontalUnits),
    normalizedCenterDifference(predictionCenter.z, referenceCenter.z, verticalUnits));
  // The two footprint bounding radii sum to at most sqrt(2) normalized units.
  if (abs(delta.x) > 2.0 || abs(delta.y) > 2.0 || abs(delta.z) >= 1.0) { return 0.0; }
  let verticalOverlap = min(
    min(predicted.z, expected.z), 0.5 * (predicted.z + expected.z) - abs(delta.z));
  if (verticalOverlap <= 0.0) { return 0.0; }

  let referenceXAxis = vec2f(cos(referenceCenter.w), sin(referenceCenter.w));
  let referenceYAxis = vec2f(-referenceXAxis.y, referenceXAxis.x);
  let predictionXAxis = vec2f(cos(predictionCenter.w), sin(predictionCenter.w));
  let relativeXAxis = vec2f(dot(predictionXAxis, referenceXAxis), dot(predictionXAxis, referenceYAxis));
  let relativeYAxis = vec2f(-relativeXAxis.y, relativeXAxis.x);
  let center = vec2f(dot(delta.xy, referenceXAxis), dot(delta.xy, referenceYAxis));
  let horizontalHalfEdge = relativeXAxis * (0.5 * predicted.x);
  let verticalHalfEdge = relativeYAxis * (0.5 * predicted.y);
  let referenceHalfSize = 0.5 * expected.xy;
  var area = 0.0;
  // At high size disparity, adding small offsets to the center can erase its
  // corners. Test strict interior containment in both box frames before clipping.
  // The margin exceeds the projection roundoff and keeps boundary cases on the clip path.
  let containmentMargin = 1.0 - 0.00000095367431640625;
  let predictionHalfSize = 0.5 * predicted.xy;
  let disparity = 0.00000095367431640625;
  if (predictionCenter.w == 0.0 && referenceCenter.w == 0.0 &&
      min(min(predicted.x, predicted.y), min(expected.x, expected.y)) <= disparity) {
    // Subtract the displacement from the larger half extent before adding
    // the smaller one. Near an outer face the subtraction retains the gap
    // even when adding the small box's half extent to its center loses it.
    let narrower = min(predicted.xy, expected.xy);
    let wider = max(predicted.xy, expected.xy);
    let overlap = clamp((0.5 * wider - abs(delta.xy)) + 0.5 * narrower, vec2f(0.0), narrower);
    area = overlap.x * overlap.y;
  } else if (min(predicted.x, predicted.y) <= disparity &&
      all(abs(center) + abs(horizontalHalfEdge) + abs(verticalHalfEdge) <
        containmentMargin * referenceHalfSize)) {
    area = predicted.x * predicted.y;
  } else if (min(expected.x, expected.y) <= disparity &&
      all(vec2f(abs(dot(center, relativeXAxis)), abs(dot(center, relativeYAxis))) +
        abs(relativeXAxis) * referenceHalfSize.x + abs(relativeYAxis) * referenceHalfSize.y <
        containmentMargin * predictionHalfSize)) {
    area = expected.x * expected.y;
  } else {
    var footprint = Footprint(array<vec2f, 8>(
      center - horizontalHalfEdge - verticalHalfEdge, center + horizontalHalfEdge - verticalHalfEdge,
      center + horizontalHalfEdge + verticalHalfEdge, center - horizontalHalfEdge + verticalHalfEdge,
      vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0)), 4u);
    footprint = clipFootprint(footprint, 0u, 1.0, referenceHalfSize.x);
    footprint = clipFootprint(footprint, 0u, -1.0, referenceHalfSize.x);
    footprint = clipFootprint(footprint, 1u, 1.0, referenceHalfSize.y);
    footprint = clipFootprint(footprint, 1u, -1.0, referenceHalfSize.y);

    area = footprintArea(footprint);
  }
  let predictionVolume = predicted.x * predicted.y * predicted.z;
  let referenceVolume = expected.x * expected.y * expected.z;
  let intersection = min(min(predictionVolume, referenceVolume), area * verticalOverlap);
  let unionVolume = max(predictionVolume, referenceVolume) + (min(predictionVolume, referenceVolume) - intersection);
  if (unionVolume <= 0.0 || !isFiniteValue(unionVolume)) { return getNaN(); }
  return clamp(intersection / unionVolume, 0.0, 1.0);
}
`;
